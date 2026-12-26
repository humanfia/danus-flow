import Lean

/-! Read-only pass for Lean 4.36. All expression data comes from successful
command elaboration. No synthesis calls are needed to identify instances. -/
open Lean Elab Meta

namespace Reify

structure Site where
  start : Nat
  stop : Nat
  target : String
  deriving FromJson, ToJson, Inhabited

structure Pin where
  path : Array Nat
  cls : Name
  goal : String
  value : String
  head : Name
  deriving ToJson, BEq, Inhabited

def render (e : Expr) : MetaM String := do
  return (← PrettyPrinter.ppUsing e PrettyPrinter.delab).pretty 1000000

/-- Explicitly serialize simple instance chains so the new binding itself
does not repeat expensive recursive search. Larger constructor applications
use Lean's normal delaborator with the expected type. -/
partial def chain (e : Expr) (fuel : Nat := 128) : MetaM (Option String) := do
  if fuel == 0 || e.getAppNumArgs > 4 then return none
  let some head := e.getAppFn.constName? | return none
  let some ci := (← getEnv).find? head | return none
  if isPrivateName head || head.isInternal then return none
  let mut ty := ci.type
  let mut result := "@" ++ head.toString
  let mut nested := false
  for a in e.getAppArgs do
    unless ty.isForall do return none
    if ty.binderInfo.isInstImplicit then
      if nested then return none
      nested := true
      let some arg ← chain a (fuel - 1) | return none
      result := result ++ " (" ++ arg ++ ")"
    else
      unless a.isLit || a.isFVar || a.isConst || a.isAppOf ``OfNat.ofNat do return none
      result := result ++ " (" ++ (← render a) ++ ")"
    ty := ty.bindingBody!
  if !nested && fuel == 128 then return none
  return some result

def classMatches (target : String) (cls : Name) : Bool :=
  match cls with
  | .str _ last => target.contains last
  | _ => false

/-- Follow only instance binders in actual applications, lifting dependent
arguments back over any lambdas that bound their free indices. -/
partial def pins (target : String) (e : Expr) (path : Array Nat := #[]) (lams : List Expr := []) :
    StateT (Std.HashSet (Expr × List Expr) × Array Pin) MetaM Unit := do
  let e := e.consumeMData
  let key := (e, if e.hasLooseBVars then lams else [])
  if (← get).1.contains key then return
  modify fun (seen, ps) => (seen.insert key, ps)
  if e.isLambda then
    pins target e.bindingBody! path (e :: lams)
    return
  let some fn := e.getAppFn.constName? | return
  let some ci := (← getEnv).find? fn | return
  let mut ty := ci.instantiateTypeLevelParams e.getAppFn.constLevels!
  let args := e.getAppArgs
  for a in args, idx in [:args.size] do
    unless ty.isForall do break
    let inst := ty.binderInfo.isInstImplicit
    let dom := ty.bindingDomain!
    ty := ty.bindingBody!
    unless inst do continue
    let a := a.consumeMData
    let next := path.push idx
    let rawClass := dom.getForallBody.getAppFn.constName?
    if !a.hasExprMVar && rawClass.all (classMatches target) then
      let domain := dom.instantiateRevRange 0 idx args
      if let some cls := domain.getForallBody.getAppFn.constName? then
        if classMatches target cls then
          let arg := if a.hasLooseBVars then lams.foldl (fun b l => l.updateLambdaE! l.bindingDomain! b) a else a
          if let some head := arg.getLambdaBody.getAppFn.constName? then
            unless arg.hasLooseBVars do
              let goal ← render (← if domain.hasLooseBVars || domain.hasExprMVar then inferType arg else pure domain)
              let value ← if let some full ← chain arg then pure full else render arg
              modify fun (seen, ps) => (seen, ps.push ⟨next, cls, goal, value, head⟩)
              if goal == target then continue
    pins target a next lams

def extract (site : Site) (e : Expr) : MetaM (Array Pin) := do
  let (_, (_, ps)) ← (pins site.target e).run ({}, #[])
  return ps

structure Hit where
  kind : String
  start : Nat
  stop : Nat
  pins : Array Pin
  rules : Array (Nat × Nat) := #[]
  deriving ToJson, Inhabited

/-- Only expose sites in declaration values. Header locations and commands
outside declarations are not candidates. -/
partial def inBody (site : Site) (stx : Syntax) : Bool := Id.run do
  if let some r := stx.getRange? then
    if r.start.byteIdx > site.start || r.stop.byteIdx < site.stop then return false
    if stx.isOfKind ``Parser.Command.declValSimple ||
       stx.isOfKind ``Parser.Command.declValEqns ||
       stx.isOfKind ``Parser.Command.whereStructInst then return true
  return stx.getArgs.any (inBody site)

/-- Rule spans exclude commas but include symmetry annotations. Only the
plain, unconfigured rewrite form is eligible for separate tactic steps. -/
def rwSpans (stx : Syntax) : Array (Nat × Nat) := Id.run do
  unless stx.isOfKind ``Parser.Tactic.rwSeq && stx[1][0].getNumArgs == 0 &&
      stx[3].isNone do return #[]
  let mut spans := #[]
  for rule in stx[2][1].getSepArgs do
    let some r := rule.getRange? | return #[]
    spans := spans.push (r.start.byteIdx, r.stop.byteIdx)
  return spans

def inspectInfo (trees : PersistentArray InfoTree) (site : Site) : IO (Array Hit) := do
  let hits ← IO.mkRef (#[] : Array Hit)
  let heads ← IO.mkRef (#[] : Array Name)
  for t in trees do
    t.visitM' (postNode := fun ctx info _ => do
      let some r := info.stx.getRange? | return
      let l := r.start.byteIdx
      let h := r.stop.byteIdx
      unless l ≤ site.start && site.stop ≤ h do return
      let kind := toString info.stx.getKind
      match info with
      | .ofTermInfo i =>
        unless l == site.start && h == site.stop do return
        let ps ← i.runMetaM ctx do
          let e ← instantiateMVars i.expr
          if let some name := e.getAppFn.constName? then heads.modify (·.push name)
          extract site e
        hits.modify (·.push ⟨"term", l, h, ps, #[]⟩)
      | .ofTacticInfo i =>
        let mut ps := #[]
        if info.stx.getKind == `null && !((← heads.get).isEmpty) then
          if let g :: _ := i.goalsBefore then
            if let some d := i.mctxBefore.findDecl? g then
              ps ← {ctx with mctx := i.mctxAfter : ContextInfo}.runMetaM d.lctx do
                let e ← instantiateMVars (mkMVar g)
                let names ← heads.get
                let some app := e.find? fun x => x.isApp && names.contains (x.getAppFn.constName?.getD .anonymous)
                  | return #[]
                extract site app
        if !ps.isEmpty || info.stx.getHeadInfo matches .original .. then
          hits.modify (·.push ⟨kind, l, h, ps, rwSpans info.stx⟩)
      | _ => pure ())
  return ← hits.get

end Reify

unsafe def main (args : List String) : IO Unit := do
  let [file, setup, input, output] := args |
    throw (IO.userError "expected source, module setup, sites and output paths")
  let m ← ModuleSetup.load setup
  let .ok sites := (Json.parse (← IO.FS.readFile input) >>= fromJson? (α := Array Reify.Site)) |
    throw (IO.userError "invalid sites")
  initSearchPath (← findSysroot)
  enableInitializersExecution
  m.dynlibs.forM Lean.loadDynlib
  let ic := Parser.mkInputContext (← IO.FS.readFile file) file
  let (header, ps, msgs) ← Parser.parseHeader ic
  let opts := m.options.toOptions
  let (env, msgs) ← if m.importArts.isEmpty && m.imports?.isNone && !m.isModule then
      let (env, msgs) ← processHeader header opts msgs ic (plugins := m.plugins) (mainModule := m.name)
      pure (env.setModulePackage m.package?, msgs)
    else
      processHeaderCore (HeaderSyntax.startPos header)
        (m.imports?.getD (HeaderSyntax.imports header)) (m.isModule || HeaderSyntax.isModule header)
        opts msgs ic (plugins := m.plugins) (mainModule := m.name) (arts := m.importArts)
        (package? := m.package?) (headerStx? := header)
  let state ← IO.processCommands ic ps { Command.mkState env msgs opts with infoState.enabled := true }
  if state.commandState.messages.hasErrors then
    for msg in state.commandState.messages.toList do
      if msg.severity == .error then IO.eprintln (← msg.toString)
    throw (IO.userError "PaperLean elaboration failed")
  for site in sites do
    unless state.commands.any (Reify.inBody site) do
      throw (IO.userError "diagnostic outside declaration value")
  let results ← sites.mapM (Reify.inspectInfo state.commandState.infoState.trees)
  IO.FS.writeFile output (toJson results).compress
