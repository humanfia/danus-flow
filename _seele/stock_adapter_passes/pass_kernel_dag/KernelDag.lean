import Lean
open Lean Meta

namespace KernelDag
/- Explicit fallback for terms that would grow exponentially in ordinary
   syntax. Hash-cons **before** printing. The reader is a pure left fold over
   earlier nodes, with all arguments, binder types and universes present. -/
structure Table where
  levels : LevelMap Nat := {}
  nodes : ExprStructMap Nat := {}
  rows : Array String := #[]
abbrev PrintM := StateT Table (Except String)

def nameText (n : Name) : PrintM String := do
  let s := n.toString false
  let back := (s.splitOn ".").foldl (fun acc p => match p.toNat? with
    | some i => Name.num acc i
    | none => Name.str acc p) Name.anonymous
  unless back == n && !s.toList.any Char.isWhitespace do
    throw s!"cannot encode name {n}"
  return s

def levels (l : Level) : PrintM Nat := do
  if let some idx := (← get).levels[l]? then return idx
  let line ← match l with
    | .param n => pure s!"u {← nameText n}"
    | .zero => pure "z"
    | .succ x => pure s!"s {← levels x}"
    | .max a b => pure s!"m {← levels a} {← levels b}"
    | .imax a b => pure s!"i {← levels a} {← levels b}"
    | .mvar _ => throw "unexpected level metavariable"
  let i := (← get).levels.size
  modify fun st => {st with levels := st.levels.insert l i, rows := st.rows.push line}
  return i

def binderText : BinderInfo → String
  | .implicit => "i"
  | .strictImplicit => "s"
  | .instImplicit => "c"
  | .default => "e"

partial def node (e : Expr) : PrintM Nat := do
  if let some i := (← get).nodes.get? e then return i
  let row ← match e with
    | .const n us =>
      let ids ← us.mapM levels
      pure <| String.intercalate " " (["c", ← nameText n] ++ ids.map toString)
    | .sort u => pure s!"t {← levels u}"
    | .bvar i => pure s!"v {i}"
    | .app f a => pure s!"a {← node f} {← node a}"
    | .lam _ t b bi => pure s!"l {binderText bi} {← node t} {← node b}"
    | .forallE _ t b bi => pure s!"p {binderText bi} {← node t} {← node b}"
    | .letE _ t v b nd => pure s!"d {if nd then 1 else 0} {← node t} {← node v} {← node b}"
    | .proj n i b => pure s!"r {← nameText n} {i} {← node b}"
    | .lit (.natVal n) => pure s!"n {n}"
    | .lit (.strVal s) => pure (String.intercalate " " ("q" :: s.toList.map (toString ·.toNat)))
    | .mdata _ b => return ← node b
    | .mvar _ | .fvar _ => throw "unclosed term"
  let i := (← get).nodes.size
  modify fun st => {st with nodes := st.nodes.insert e i, rows := st.rows.push row}
  return i

def explicitTerm (reader : String) (e : Expr) : MetaM String := do
  -- Use the delaborator's root context with a shared-expression backend.
  -- Default tree delaboration of this branch could require millions of nodes.
  withOptions (fun o => (o.setBool `pp.all true).setBool `pp.beta false) do
    let (text, _) ← PrettyPrinter.delabCore e {} do
      let term ← PrettyPrinter.Delaborator.SubExpr.getExpr
      match (node term).run {} with
      | .error msg => throwError msg
      | .ok (i, st) =>
        unless i+1 == st.nodes.size do throwError "invalid root index"
        return String.intercalate "\n" st.rows.toList
    return reader.replace "DAG_LITERAL" (reprStr text)

partial def smallTree (e : Expr) (fuel : Nat) : Nat :=
  if fuel == 0 then 0 else
  match e with
  | .app a b | .forallE _ a b _ | .lam _ a b _ => smallTree b (smallTree a (fuel-1))
  | .letE _ t v b _ => smallTree b (smallTree v (smallTree t (fuel-1)))
  | .mdata _ b | .proj _ _ b => smallTree b (fuel-1)
  | _ => fuel-1

def ordinary (e : Expr) : MetaM String :=
  withOptions (fun o => ((o.setBool `pp.all true).setBool `pp.privateNames false).setBool `pp.fullNames true) do
    let stx ← PrettyPrinter.delab e
    let text := (← PrettyPrinter.ppTerm stx).pretty 100000
    if text.contains "⋯" || text.contains "✝" then throwError "lossy delaboration"
    return text

def render (reader : String) (e : Expr) (limit : Nat) : MetaM String := do
  if smallTree e limit > 0 then
    try return ← ordinary e catch _ => pure ()
  if reader.isEmpty then throwError "unsupported large term without term elaborator imports"
  explicitTerm reader e

/-- Canonicalize sharing before counting. The partition must be independent of
the compiler's original pointer sharing. -/
def dagSize (e : Expr) : IO Nat := (ShareCommon.shareCommon' e).numObjs

structure Config where
  dataMode : Bool
  ns : Name
  stem : String
  reader : String
  chunk : Nat
  printLimit : Nat
  bound : Nat

structure State where
  pieces : Array String := #[]
  stats : Array Json := #[]
  cache : ExprStructMap Expr := {}

abbrev SliceM := StateRefT State MetaM

def emit (cfg : Config) (params : List Name) (type value : Expr) : SliceM Name := do
  let ix := (← get).pieces.size
  let base := Name.mkSimple s!"_kstep_{cfg.stem}_{ix}"
  let decl := mkPrivateName (← getEnv) (cfg.ns ++ base)
  let ps := (List.range params.length).map fun i => Name.mkSimple s!"kdU{cfg.stem}_{i}"
  let rename := fun (e : Expr) => e.instantiateLevelParams params (ps.map mkLevelParam)
  let ty := rename type
  let val := rename value
  let ntype ← dagSize ty
  let nval ← dagSize val
  unless nval ≤ cfg.bound && ntype ≤ cfg.bound do
    throwError "closed term too large ({nval} value and {ntype} type nodes)"
  let tyText ← render cfg.reader ty cfg.printLimit
  let valText ← render cfg.reader val cfg.printLimit
  addDecl <| .thmDecl {name := decl, levelParams := ps, type := ty, value := val}
  let suffix := if ps.isEmpty then "" else ".{" ++ String.intercalate ", " (ps.map toString) ++ "}"
  let text := s!"private theorem {base}{suffix} :\n    {tyText} :=\n  {valText}\n\n"
  let stat := Json.mkObj [("name", toJson base), ("typeNodes", toJson ntype),
    ("valueNodes", toJson nval), ("explicit", toJson (text.contains "by_elab"))]
  modify fun s => {s with pieces := s.pieces.push text, stats := s.stats.push stat}
  return decl

/- Only cut complete proof terms. Closure abstracts the transitive free
   telescope and zeta-expands dependent lets. Each replacement refers only
   to checked earlier theorem constants. -/
partial def slice (cfg : Config) (e : Expr) (root := false) : SliceM Expr := do
  if e.isAtomic then return e
  if let some u := (← get).cache.get? e then return u
  if (← dagSize e) < cfg.chunk then return e
  unless root || cfg.dataMode || (← isProof e) do return e
  let v ← match e with
    | .app .. =>
      let f := e.getAppFn
      let args ← e.getAppArgs.mapM (slice cfg ·)
      pure <| mkAppN (← slice cfg f) args
    | .lam n t b bi =>
      withLocalDecl n bi t fun x => do
        let body ← slice cfg (b.instantiate1 x) true
        return mkLambda n bi t (body.abstract #[x])
    | .letE n t v b nd =>
      let val ← slice cfg v
      withLetDecl n t val (nondep := nd) fun x => do
        let body ← slice cfg (b.instantiate1 x) true
        return mkLet n t val (body.abstract #[x]) nd
    | .mdata _ b => slice cfg b root
    | _ => pure e
  let mut result := v
  if !root && (← dagSize v) ≥ cfg.chunk then
    let t ← inferType v
    if ← isProp t then
      let r ← Closure.mkValueTypeClosure t v true
      if (← dagSize r.value) ≤ cfg.bound && (← dagSize r.type) ≤ cfg.bound then
        let k ← emit cfg r.levelParams.toList r.type r.value
        result := mkAppN (mkConst k r.levelArgs.toList) r.exprArgs
  modify fun s => {s with cache := s.cache.insert e result}
  return result

structure Job where
  decl : String
  «namespace» : String
  args : Array String
  stem : String
  reader : String
  printLimit : Nat
  bound : Nat
deriving FromJson

/-- The source already binds these parameters. A parenthesized lambda with
explicit binders can be applied back to all of them without instance synthesis. -/
def explicitPrefix (e : Expr) (n : Nat) : Expr :=
  match n, e with
  | k+1, .lam name t b _ => mkLambda name .default t (explicitPrefix b k)
  | _, _ => e

def processTarget (job : Job) (ci : ConstantInfo) : MetaM Json := do
  let value ← match ci with
    | .thmInfo info => pure info.value
    | .defnInfo info => pure info.value
    | _ => throwError "unsupported declaration kind for {ci.name}"
  if ci.isUnsafe || value.hasSorry || ci.type.hasSorry then throwError "invalid target"
  let axioms ← collectAxioms ci.name
  let ns := if job.«namespace» == "[anonymous]" then Name.anonymous else job.«namespace».toName
  let chunk := min 1800 (max 384 ((← dagSize value) / 4))
  let hasElab := (← getEnv).contains ``Lean.Elab.Term.TermElabM
  let printLimit := if hasElab then job.printLimit else 4800
  let cfg : Config := ⟨!(← isProp ci.type), ns, job.stem, (if hasElab then job.reader else ""), chunk, printLimit, job.bound⟩
  let ((call, n), st) ← (do
      let val ← slice cfg value true
      let call ← if ← isProp ci.type then do
        let k ← emit cfg ci.levelParams ci.type val
        let ref := mkConst k (ci.levelParams.map mkLevelParam)
        let text ← withOptions (fun o => ((o.setBool `pp.explicit true).setBool `pp.universes false).setBool `pp.privateNames false) do
          let syntaxRef ← PrettyPrinter.delab ref
          return (← PrettyPrinter.ppTerm syntaxRef).pretty 100000
        let short := (privateToUserName k).getString!
        pure <| if text == short || text == "@" ++ short then "@" ++ short else
          "@_root_." ++ (privateToUserName k).toString
      else do
        -- Data definitions remain definitions. Only their proof arguments
        -- can be hidden behind opaque theorems.
        if (← dagSize val) > cfg.bound then throwError "unsplit data term exceeds node cap"
        let text ← render cfg.reader (explicitPrefix val job.args.size) cfg.printLimit
        pure ("(" ++ text ++ ")")
      pure (call, ← dagSize val) : SliceM _).run {}
  let body := if job.args.isEmpty then call else
    "by\n  expose_names\n  exact " ++ String.intercalate " " (call :: job.args.toList)
  return Json.mkObj [("decl", toJson ci.name), ("helpers", toJson (String.join st.pieces.toList)),
    ("body", toJson body), ("stats", toJson st.stats), ("axioms", toJson axioms),
    ("originalNodes", toJson (← dagSize value)), ("finalNodes", toJson n)]

def generate (setupName reference jobsPath output : String) : IO Unit := do
  let setup ← ModuleSetup.load setupName
  let jobs : Array Job ← IO.ofExcept (Json.parse (← IO.FS.readFile jobsPath) >>= fromJson?)
  let path : System.FilePath := reference
  let parts := if setup.isModule then
      #[#[path, path.addExtension "server", path.addExtension "private"],
        #[path.withExtension "ir.sig", path.withExtension "ir"]]
    else #[#[path]]
  let arts := setup.importArts.insert setup.name (.ofArrays parts)
  let opts := setup.options.toOptions
  let env ← importModules #[{module := setup.name}] opts (leakEnv := true) (loadExts := true) (arts := arts)
  let env := (env.setMainModule setup.name).setExporting false
  let some idx := env.getModuleIdx? setup.name | throw <| IO.userError "reference not imported"
  let data := env.header.moduleData[idx.toNat]!
  let mut rows := #[]
  let ctx : Core.Context := { fileName := jobsPath, fileMap := default, options := opts }
  let _ ← (do
    for ci in data.constants do
      if ci.isAxiom then throwError "unexpected local axiom {ci.name}"
      for n in ← collectAxioms ci.name do
        unless [``propext, ``Classical.choice, ``Quot.sound].contains n do
          throwError "unexpected axiom {n} in {ci.name}"
    : MetaM Unit).toIO ctx { env }
  for job in jobs do
    let some ci := data.constants.find? (·.name.toString == job.decl)
      | throw <| IO.userError s!"unknown declaration {job.decl}"
    let (row, _, _) ← (processTarget job ci).toIO ctx { env }
    rows := rows.push row
  IO.FS.writeFile output (Json.arr rows).compress
end KernelDag

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let [setup, reference, jobs, dest] := args | throw (IO.userError "setup reference jobs dest")
  KernelDag.generate setup reference jobs dest
