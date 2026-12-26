/-
Inspect theorem proofs with the compiler which accepted them. Only expressions with a
complete local telescope and original syntax ranges can become source edits.
-/
import Lean

open Lean Elab Meta

namespace Slice

structure Span where
  start : Nat
  stop : Nat
  deriving BEq, Inhabited, ToJson

def span? (s : Syntax) : Option Span := do
  let r ← s.getRange?
  return ⟨r.start.byteIdx, r.stop.byteIdx⟩

partial def findNode? (s : Syntax) (kind : Name) : Option Syntax := Id.run do
  if s.isOfKind kind then return some s
  for c in s.getArgs do
    if let some n := findNode? c kind then return some n
  return none

/-- The RHS may be nested in a null node, for example in an obtain pattern. -/
partial def rhs? (s : Syntax) : Option Syntax := Id.run do
  let args := s.getArgs
  for i in [:args.size] do
    if args[i]!.getAtomVal == ":=" then
      if let some t := args[i+1]? then return some t
    if let some t := rhs? args[i]! then return some t
  return none

structure Binding where
  name : String
  site : Span
  deriving ToJson

def letName? (s : Syntax) : Option String := do
  let d ← findNode? s `Lean.Parser.Term.letIdDecl
  let n ← findNode? d[0] `ident
  return n.getId.toString

/-- 'letI' elaborates by substitution and can disappear from the tactic context.
Keep the actual syntax of a subsequent let together with its preceding letI. -/
partial def letSources (s : Syntax) : Array Binding := Id.run do
  let mut acc := #[]
  if s.isOfKind `Lean.Parser.Term.letI then
    if let some r := span? s then
      if let some inner := s.getArgs.find? (·.isOfKind `Lean.Parser.Term.let) then
        let some part := findNode? inner `Lean.Parser.Term.letDecl | return acc
        if let some n := letName? part then
          if let some e := span? part then
            acc := acc.push { name := n, site := ⟨r.start, e.stop⟩ : Binding }
  for c in s.getArgs do acc := acc ++ letSources c
  return acc

structure Param where
  name : String
  arg : Option String
  type : String
  value : Option String
  inst : Bool
  deriving ToJson

structure Cut where
  kind : String
  site : Span
  params : Array Param
  target : String
  nodes : Nat
  deriving ToJson

/-- Walk the shared expression once, with structural deduplication. -/
def dagSize (e : Expr) : IO Nat := do
  let count ← IO.mkRef 0
  e.forEach fun _ => count.modify (· + 1)
  count.get

def render (t : Expr) : MetaM String := do
  return (← ppExpr t).pretty 10000

/-- Close the goal over exactly its proof and type dependencies. Ordinary have
hypotheses are parameters. Dependent lets retain their definitions. -/
def close (kind : String) (site : Span) (proof : Expr) (expected : Option Expr) :
    MetaM (Option Cut) := do
  let proof ← instantiateMVars proof
  if proof.hasMVar || proof.hasSorry then return none
  let t ← match expected with
    | some t => instantiateMVars t
    | none => inferType proof
  if t.hasMVar || t.hasSorry || !(← isProp t) then return none
  let mut used := collectFVars (collectFVars {} t) proof
  let ctx ← getLCtx
  let mut deps := #[]
  for id in ctx.getFVarIds.reverse do
    unless used.fvarSet.contains id do continue
    let d := ctx.get! id
    if d.isImplementationDetail then return none
    let ty ← instantiateMVars d.type
    let val ← d.value?.mapM instantiateMVars
    if ty.hasMVar || val.any (·.hasMVar) then return none
    used := collectFVars used ty
    if let some e := val then used := collectFVars used e
    deps := deps.push (id, ty, val)
  if deps.size != used.fvarIds.size then return none
  let mut renamed := ctx
  let mut args := #[]
  for (id, _, val) in deps.reverse do
    let d := ctx.get! id
    let accessible := (ctx.getRoundtrippingUserName? id).isSome &&
      !d.userName.hasMacroScopes && d.userName.isAtomic
    let inst := d.binderInfo.isInstImplicit
    if !accessible then
      if val.isNone && !inst then return none
      let fresh := renamed.getUnusedName (Name.mkSimple s!"_auxVar{args.size}")
      renamed := renamed.setUserName id fresh
    args := args.push (if val.isSome || inst then none else some d.userName.toString)
  withLCtx renamed (← getLocalInstances) do
    let mut params := #[]
    for (id, ty, val) in deps.reverse, arg in args do
      let d := renamed.get! id
      params := params.push {
        name := d.userName.toString, arg, type := ← render ty
        value := ← val.mapM render, inst := d.binderInfo.isInstImplicit : Param }
    return some { kind, site, params, target := ← render t, nodes := ← dagSize proof }

structure Site where
  kind : String
  span : Span
  deriving Inhabited

def localSites (steps : Array Syntax) : Array Site := Id.run do
  let mut sites := #[]
  for step in steps do
    let tag := step[0].getAtomVal
    unless tag == "obtain" || tag == "have" || tag == "let" do continue
    let some rhs := rhs? step | continue
    let some r := span? rhs | continue
    if step.getTailPos?.map (·.byteIdx) != some r.stop then continue
    sites := sites.push ⟨if rhs.isOfKind ``Parser.Term.byTactic then "by" else tag, r⟩
  return sites

/-- Only descend through open-in wrappers. A local option scope must never
be duplicated or moved onto a helper. -/
partial def unwrap? (s : Syntax) : Option Syntax := do
  if s.isOfKind ``Parser.Command.declaration then return s
  guard (s.isOfKind `Lean.Parser.Command.in && s[0].isOfKind `Lean.Parser.Command.open)
  unwrap? s[2]

def inspect (cs : Command.State) (cmd : Syntax) : IO (Option Json) := do
  let some outer := span? cmd | return none
  let some dc := unwrap? cmd | return none
  let some dr := span? dc | return none
  let some decl := findNode? dc ``Parser.Command.declValSimple | return none
  let some body := rhs? decl | return none
  unless body.isOfKind ``Parser.Term.byTactic do return none
  let some seq := findNode? body ``Parser.Tactic.tacticSeq1Indented | return none
  let some br := span? seq | return none
  let steps := seq[0].getArgs.filter fun s => !s.isAtom && (span? s).isSome
  if steps.isEmpty then return none
  let sites := localSites steps
  let mut bindings := letSources dc
  for step in steps do
    if step[0].getAtomVal == "let" then
      if let some n := letName? step then
        if let some r := span? step then bindings := bindings.push ⟨n,r⟩
  -- Suffix cuts split consecutive tactics before or after a final rewrite.
  let tails := if steps.size > 1 then (steps.extract (max 1 (steps.size - 2)) steps.size) else #[]
  let cuts ← IO.mkRef (#[] : Array Cut)
  let parent ← IO.mkRef (none : Option Name)
  let counts ← IO.mkRef (0,0)
  for tree in cs.infoState.trees do
    tree.visitM' (postNode := fun ctx info _ => do
      let some r := span? info.stx | return
      unless br.start ≤ r.start && r.stop ≤ br.stop do return
      let some name := ctx.parentDecl? | return
      let some ci := cs.env.find? name | return
      unless ci.isTheorem do return
      if let some n ← parent.get then
        unless name == n do return
      else parent.set (some name)
      let mut result := none
      try
        match info with
        | .ofTacticInfo i =>
          counts.modify fun (a,b) => (a+1,b)
          let [g] := i.goalsBefore | return
          let some gd := i.mctxBefore.findDecl? g | return
          let bySite := sites.find? fun p => p.kind == "by" && p.span.start == r.start
          if i.stx.getAtomVal == "by" && bySite.isSome then
            result ← ctx.runMetaM gd.lctx <| close "by" bySite.get!.span (mkMVar g) gd.type
          else if tails.any (fun s => s.getKind == i.stx.getKind && span? s == some r) then
            result ← ctx.runMetaM gd.lctx <| close "suffix" ⟨r.start,br.stop⟩ (mkMVar g) gd.type
        | .ofTermInfo i =>
          counts.modify fun (a,b) => (a,b+1)
          let some site := sites.find? fun p => p.kind != "by" && p.span == r | return
          result ← ctx.runMetaM i.lctx <| close site.kind r i.expr none
        | _ => return
      catch e =>
        IO.eprintln s!"skipping unsupported expression at {r.start}: {e}"
      if let some cut := result then cuts.modify (·.push cut))
  let some name ← parent.get | return none
  let some ci := cs.env.find? name | return none
  unless ci.isTheorem do return none
  let value := ci.value! (allowOpaque := true)
  if value.hasSorry || value.hasMVar || ci.type.hasSorry then
    throw (IO.userError "incomplete theorem")
  let (tactics, terms) ← counts.get
  return some <| Json.mkObj [
    ("name", toJson name), ("outer", toJson outer), ("declaration", toJson dr),
    ("body", toJson br), ("levels", toJson ci.levelParams),
    ("proofNodes", toJson (← dagSize value)), ("typeNodes", toJson (← dagSize ci.type)),
    ("tactics", toJson tactics), ("terms", toJson terms),
    ("bindings", toJson bindings), ("cuts", toJson (← cuts.get))]

end Slice

unsafe def main (args : List String) : IO Unit := do
  let src :: conf :: output :: lines := args | throw (IO.userError "source setup output lines...")
  let setup ← ModuleSetup.load conf
  initSearchPath (← IO.getEnv "LEAN_SYSROOT").get!
  enableInitializersExecution
  setup.dynlibs.forM Lean.loadDynlib
  let ic := Parser.mkInputContext (← IO.FS.readFile src) src
  let (hdr, ps, msgs) ← Parser.parseHeader ic
  let opts := setup.options.toOptions
  let (env, msgs) ← processHeaderCore (HeaderSyntax.startPos hdr)
    (setup.imports?.getD (HeaderSyntax.imports hdr)) (setup.isModule || HeaderSyntax.isModule hdr)
    opts msgs ic (plugins := setup.plugins) (mainModule := setup.name) (arts := setup.importArts)
    (package? := setup.package?) (headerStx? := hdr)
  let st ← IO.processCommands ic ps { Command.mkState env msgs opts with infoState.enabled := true }
  if st.commandState.messages.hasErrors then
    for m in st.commandState.messages.toList do
      if m.severity == .error then IO.eprintln (← m.toString)
    throw (IO.userError "PaperLean elaboration failed")
  let mut results := #[]
  for cmd in st.commands do
    let some r := cmd.getRange? | continue
    let first := (ic.fileMap.toPosition r.start).line
    let last := (ic.fileMap.toPosition r.stop).line
    if lines.any (fun l => first ≤ l.toNat! && l.toNat! ≤ last) then
      if let some j ← Slice.inspect st.commandState cmd then results := results.push j
  IO.FS.writeFile output (toJson results).compress
