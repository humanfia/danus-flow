/- Run the original frontend to locate declaration boundaries and the telescope
   visible at the start of the value. Only byte ranges are used to edit source. -/
import Lean
open Lean Meta Elab

namespace DagLocate

def contextArgs (lctx : LocalContext) (ctx : ContextInfo) : IO (Array String) :=
  ctx.runMetaM lctx do
    withExposedNames do
      let mut names := #[]
      for decl in ← getLCtx do
        if !decl.isImplementationDetail then names := names.push decl.userName.toString
      return names

def locate (file setupPath dest : String) (targets : List String) : IO Unit := do
  let setup ← ModuleSetup.load setupPath
  let opts := setup.options.toOptions
  let ictx := Parser.mkInputContext (← IO.FS.readFile file) file
  let (header, ps, msgs) ← Parser.parseHeader ictx
  let (env, msgs) ← processHeaderCore (HeaderSyntax.startPos header)
    (HeaderSyntax.imports header) (HeaderSyntax.isModule header) opts msgs ictx
    (mainModule := setup.name) (package? := setup.package?) (arts := setup.importArts) (leakEnv := true)
  let state ← IO.processCommands ictx ps { Command.mkState env msgs opts with infoState.enabled := true }
  let cs := state.commandState
  if cs.messages.hasErrors then
    for m in cs.messages.toList do
      if m.severity == .error then IO.eprintln (← m.toString)
    throw <| IO.userError "input failed PaperLean elaboration"
  let mut rows := #[]
  for cmd in state.commands do
    let some r := cmd.getRange? | continue
    let some val := cmd.find? (·.isOfKind ``Parser.Command.declValSimple) | continue
    let some b := val[1].getRange? | continue
    let start := (ictx.fileMap.toPosition r.start).line
    let stop := (ictx.fileMap.toPosition r.stop).line
    if targets.all (fun t => t.toNat?.any (fun i => i < start || stop < i)) then continue
    let found ← IO.mkRef (none : Option Json)
    for tree in cs.infoState.trees do
      if (← found.get).isSome then break
      tree.visitM' (preNode := fun ctx i _ => do
        if (← found.get).isSome then return false
        if let some range := i.stx.getRange? then
          if range.stop < b.start || range.start > b.stop then return false
        unless i.stx.getRange? == some b do return true
        let some lctx := (match i with
          | .ofTermInfo ti => some ti.lctx
          | .ofTacticInfo ti => ti.goalsBefore.head?.bind fun g => (ti.mctxBefore.findDecl? g).map (·.lctx)
          | _ => none) | return true
        let some name := ctx.parentDecl? | return true
        unless targets.any (fun t => t == name.toString || t == (privateToUserName name).toString ||
          t.toNat?.any (fun l => start ≤ l && l ≤ stop)) do return false
        let args ← contextArgs lctx ctx
        found.set (some (Json.mkObj [
          ("decl", toJson name.toString), ("namespace", toJson ctx.currNamespace.toString),
          ("insert", toJson r.start.byteIdx), ("start", toJson b.start.byteIdx),
          ("stop", toJson b.stop.byteIdx), ("args", toJson args),
          ("firstLine", toJson start), ("lastLine", toJson stop)]))
        return false)
    if let some row ← found.get then
      rows := rows.push row
      IO.println row.compress
  if rows.isEmpty then throw <| IO.userError "no selected declaration body"
  IO.FS.writeFile dest (Json.arr rows).compress

end DagLocate

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let src :: setup :: dest :: targets := args | throw (IO.userError "source setup dest [line|name] ...")
  DagLocate.locate src setup dest targets
