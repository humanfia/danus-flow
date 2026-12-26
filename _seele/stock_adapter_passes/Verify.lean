/-
Run with the same LEAN_PATH and compiler as the package under inspection.
    lean -j 6 --run Verify.lean [--audit] report.jsonl ModuleA ModuleB ...
Each end-of-module record completes the preceding declaration records. The
audit variant omits type payloads. normalizedType is present only when
binder hygiene changes the type encoding. hasRange records whether Lean
retained a declaration range. Never consider a nonzero status a pass.
-/
module
import Lean.Data.Json
import Lean.Util.Path
import Lean.PrivateName
import Lean.Environment
import Lean.DeclarationRange
import all Lean.Util.CollectAxioms

open Lean
namespace Verify

-- Preserve Name.num versus Name.str, even for quoted and generated identifiers.
def nameData (n : Name) : Json := .arr (go n)
where
  go : Name → Array Json
    | .anonymous => #[]
    | .str p s => (go p).push (.str s)
    | .num p i => (go p).push (toJson i)

def levelData : Level → Json
  | .zero => .str "zero"
  | .succ u => .arr #[.str "succ", levelData u]
  | .max u v => .arr #[.str "max", levelData u, levelData v]
  | .imax u v => .arr #[.str "imax", levelData u, levelData v]
  | .param n => .arr #[.str "param", nameData n]
  | .mvar i => .arr #[.str "mvar", nameData i.name]

structure Dag where
  ids : ExprStructMap Nat := {}
  nodes : Array Json := #[]

-- Postorder structural interning, independent of pointer sharing. Unlike the
-- ordinary ExprMap, ExprStructMap also compares binder names and annotations.
partial def intern (e : Expr) : StateM Dag Nat := do
  if let some i := (← get).ids[ExprStructEq.mk e]? then return i
  let node : Array Json ← match e with
    | .bvar i => pure #[.str "bvar", toJson i]
    | .fvar i => pure #[.str "fvar", nameData i.name]
    | .mvar i => pure #[.str "mvar", nameData i.name]
    | .sort u => pure #[.str "sort", levelData u]
    | .const n us => pure #[.str "const", nameData n, .arr (us.toArray.map levelData)]
    | .app f a => pure #[.str "app", toJson (← intern f), toJson (← intern a)]
    | .lam n t b bi =>
      pure #[.str "lam", nameData n, toJson (← intern t), toJson (← intern b), .str (reprStr bi)]
    | .forallE n t b bi =>
      pure #[.str "forall", nameData n, toJson (← intern t), toJson (← intern b), .str (reprStr bi)]
    | .letE n t v b nd =>
      pure #[.str "let", nameData n, toJson (← intern t), toJson (← intern v),
        toJson (← intern b), toJson nd]
    | .lit (.natVal n) => pure #[.str "nat", .str (toString n)]
    | .lit (.strVal s) => pure #[.str "str", .str s]
    | .mdata d b => pure #[.str "mdata", .str (reprStr d.entries), toJson (← intern b)]
    | .proj n i b => pure #[.str "proj", nameData n, toJson i, toJson (← intern b)]
  let i := (← get).nodes.size
  modify fun s => {ids := s.ids.insert e i, nodes := s.nodes.push (.arr node)}
  return i

-- Generated hygiene scopes can change when commands are inserted before a
-- theorem. Strip them from binders only. Names of constants, type metadata,
-- universe parameters, binder visibility and user binder names stay intact.
-- Re-intern the normalized expression so sharing itself cannot affect equality.
partial def normalize (e : Expr) : StateM (ExprStructMap Expr) Expr := do
  if let some r := (← get)[ExprStructEq.mk e]? then return r
  let r ← match e with
    | .app f a => pure (mkApp (← normalize f) (← normalize a))
    | .lam n t b bi =>
      pure (mkLambda n.eraseMacroScopes bi (← normalize t) (← normalize b))
    | .forallE n t b bi =>
      pure (mkForall n.eraseMacroScopes bi (← normalize t) (← normalize b))
    | .letE n t v b nd =>
      pure (Expr.letE n.eraseMacroScopes (← normalize t) (← normalize v) (← normalize b) nd)
    | .mdata d b => pure (Expr.mdata d (← normalize b))
    | .proj n i b => pure (Expr.proj n i (← normalize b))
    | _ => pure e
  modify (·.insert e r)
  return r

def kind : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "defn"
  | .thmInfo _ => "thm"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot"
  | .inductInfo _ => "induct"
  | .ctorInfo _ => "ctor"
  | .recInfo _ => "rec"

def record (env : Environment) (audit : Bool) (mod : Name) (c : ConstantInfo) (axs : Array Name) : Json :=
  let basic := [
    ("module", toJson mod.toString), ("name", toJson c.name.toString),
    ("kind", toJson (kind c)), ("private", toJson (isPrivateName c.name)),
    ("hasRange", toJson (declRangeExt.find? env c.name).isSome),
    ("internal", toJson (privateToUserName c.name).isInternal),
    ("levels", toJson (c.levelParams.map Name.toString)),
    ("axioms", toJson ((axs.map Name.toString).qsort (· < ·)))]
  if audit then Json.mkObj basic else
    let fields := ("type", Json.arr ((intern c.type).run {}).2.nodes) :: basic
    let normalized := (normalize c.type).run' {}
    if normalized.equal c.type then Json.mkObj fields else
      Json.mkObj (("normalizedType", .arr ((intern normalized).run {}).2.nodes) :: fields)

def allowed (n : Name) : Bool :=
  n == `propext || n == `Classical.choice || n == `Quot.sound

def inspect (out : IO.FS.Handle) (audit : Bool) (names : Array Name) : IO UInt32 := do
  -- Private view loads private constants and theorem bodies, including those
  -- from Lean's module system. No user elaboration extensions are initialized.
  let env ← importModules (names.map fun n => {module := n}) {} (level := .private)
  let imported : ExportedAxiomsState := {
    importedModuleEntries := env.header.moduleNames.mapIdx fun i _ =>
      exportedAxiomsExt.getModuleEntries env i
  }
  let mut errors := 0
  for mod in names do
    let some i := env.getModuleIdx? mod | throw (IO.userError s!"Missing module {mod}")
    let cs := env.header.moduleData[i.toNat]!.constants.qsort fun c d => Name.lt c.name d.name
    -- Recompute each module's own axiom closure with the Lean collector.
    -- Imported dependencies can use the standard olean extension tables.
    let axss := CollectAxioms.runM env do
      cs.mapM fun c => CollectAxioms.collectAndGet (fun e n =>
        if e.getModuleIdxFor? n == some i then none else imported.find? e n) c.name
    for c in cs, axs in axss do
      if c.isAxiom || !axs.all allowed then
        if errors < 10 then
          IO.eprintln s!"Forbidden declaration or axiom dependency in {mod}: {c.name} {axs}"
        errors := errors + 1
      out.putStrLn (record env audit mod c axs).compress
    out.putStrLn (Json.mkObj [("module", toJson mod.toString), ("kind", .str "module")]).compress
  out.flush
  return if errors == 0 then 0 else 1

end Verify

public def main (args : List String) : IO UInt32 := do
  let audit := args.head? == some "--audit"
  let args := if audit then args.drop 1 else args
  let path :: mods := args
    | throw (IO.userError "Expected output path followed by module names")
  if mods.isEmpty then throw (IO.userError "No modules requested")
  initSearchPath (← getBuildDir)
  let names := (mods.toArray.map String.toName).qsort Name.lt
  IO.FS.withFile path .write fun out => Verify.inspect out audit names
