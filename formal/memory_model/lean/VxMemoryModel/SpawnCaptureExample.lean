import VxMemoryModel.LanguageExample
import VxMemoryModel.Check

/-!
# A task that takes a local of one pass of a loop

A `tasks` block runs a loop, and each pass starts a task that moves its local. The loop has one
stack slot for the local, so each pass writes its own value into the same slot. Here the slot is
the place 0. Pass 0 writes 10 and starts task 0. Then pass 1 writes 11. Task 0 runs only after
that write.

`byAddress` is the old lowering, in which task 0 got the address of the slot. Task 0 reads 11, the
value of pass 1, and that read races with the write of pass 1. `byCopy` is the new lowering: the
`spawn` copies the slot into a place of the task, here the place 1. Task 0 reads 10, and the fork
orders the copy before the read, so nothing races.

Each example gives one execution in the same order of events, and `check` decides it. The order
is the one of the bug: the write of pass 1 comes before the read of task 0.
-/

namespace Vx

/-- The slot of the local. -/
def slot := 0
/-- The place of task 0 that the `spawn` copies the slot into. -/
def taskCopy := 1

/-! ## The old lowering: task 0 reads the slot through its address -/

def byAddress : TaskProg where
  main := .seq (.store slot (.const 10) .plain) <| .seq (.spawn 0) <|
    .seq (.store slot (.const 11) .plain) (.join 0)
  task
    | 0 => .load 1 slot .plain
    | _ => .skip
  count := 1
  flags := 1
  marks := 2

theorem byAddress_ok : byAddress.Ok where
  main := by simp [byAddress, Stmt.Below, slot]
  task
    | 0 | _ + 1 => by simp [byAddress, Stmt.Below, slot]

/-- Events: 0 to 3 are the main code, and 4 to 6 are task 0. The flags `start 0` and `done 0` are
the places 1 and 2. -/
def byAddressData : Data 7 := Data.ofLists 7
  [.write, .write, .write, .read, .read, .read, .write]
  [.plain, .sc, .plain, .sc, .sc, .plain, .sc]
  [0, 1, 0, 2, 1, 0, 2]
  [0, 0, 0, 0, 1, 1, 1]
  ((List.range 7).flatMap fun a => (List.range 7).filterMap fun b =>
    if a < b ∧ (b < 4 ∨ 4 ≤ a) then some (a, b) else none)
  [(1, 4), (2, 5), (6, 3)]
  [(0, 2)]
  []

def byAddressLabels : Nat → Nat → Label
  | 0, 0 => ⟨.write, .plain, slot, 10, false⟩
  | 0, 1 => ⟨.write, .sc, 1, 1, false⟩
  | 0, 2 => ⟨.write, .plain, slot, 11, false⟩
  | 0, 3 => ⟨.read, .sc, 2, 1, false⟩
  | 1, 0 => ⟨.read, .sc, 1, 1, false⟩
  | 1, 1 => ⟨.read, .plain, slot, 11, false⟩
  | 1, 2 => ⟨.write, .sc, 2, 1, false⟩
  | _, _ => ⟨.fence, .plain, 0, 0, false⟩

/-- The write of pass 0, the `spawn`, the write of pass 1, and the join. -/
theorem byAddress_main : Trace (byAddress.toProg.code 0) 4 (byAddressLabels 0) :=
  .visible (.seq .store) <| .silent .seq_skip <|
    .silent (.seq (.seq (.assignAt 0 rfl Nat.one_pos))) <| .silent (.seq .seq_skip) <|
    .visible (.seq (.storeAt 0 rfl Nat.one_pos)) <| .silent .seq_skip <|
    .visible (.seq .store) <| .silent .seq_skip <|
    .visible (.waitAt 0 1 rfl Nat.one_pos) .stop

/-- Task 0 waits for `start 0`, reads the slot, and sets `done 0`. -/
theorem byAddress_task : Trace (byAddress.toProg.code 1) 3 (byAddressLabels 1) := by
  rw [TaskProg.code_succ, TaskProg.taskCode_of_lt (by decide)]
  exact .wait_seq <| .visible (.seq (.load 11)) <| .silent .seq_skip <| .visible .store .stop

def byAddressRun : byAddress.toProg.Run byAddressData.toExecution where
  val i := [10, 1, 11, 1, 1, 11, 1].getD i.val 0
  isRmw _ := false
  idx i := [0, 1, 2, 3, 0, 1, 2].getD i.val 0
  lab := byAddressLabels
  po_iff := by decide
  idx_inj := by decide
  idx_down := by decide
  lab_eq := by decide
  trace
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ => byAddress_main.prefix (by decide +revert)
    | ⟨3, _⟩ => byAddress_main
    | ⟨4, _⟩ | ⟨5, _⟩ => byAddress_task.prefix (by decide +revert)
    | ⟨6, _⟩ => byAddress_task
  rf_val := by decide
  rf_write_read := by
    simp only [Execution.IsWrite, Execution.IsRead]
    decide
  rf_source := by
    simp only [Execution.IsRead]
    decide
  rmw_iff := by decide

-- The model allows this execution, in which task 0 reads 11, the value of pass 1. It has a data
-- race: nothing orders the write of pass 1 (event 2) and the read of task 0 (event 5).
#guard byAddressData.check == some (true, true)

/-! ## The new lowering: the `spawn` copies the slot into a place of task 0 -/

def byCopy : TaskProg where
  main := .seq (.store slot (.const 10) .plain) <| .seq (.load 1 slot .plain) <|
    .seq (.store taskCopy (.reg 1) .plain) <| .seq (.spawn 0) <|
    .seq (.store slot (.const 11) .plain) (.join 0)
  task
    | 0 => .load 1 taskCopy .plain
    | _ => .skip
  count := 1
  flags := 2
  marks := 2

theorem byCopy_ok : byCopy.Ok where
  main := by simp [byCopy, Stmt.Below, slot, taskCopy]
  task
    | 0 | _ + 1 => by simp [byCopy, Stmt.Below, slot, taskCopy]

/-- Events: 0 to 5 are the main code, and 6 to 8 are task 0. The flags `start 0` and `done 0` are
the places 2 and 3. -/
def byCopyData : Data 9 := Data.ofLists 9
  [.write, .read, .write, .write, .write, .read, .read, .read, .write]
  [.plain, .plain, .plain, .sc, .plain, .sc, .sc, .plain, .sc]
  [0, 0, 1, 2, 0, 3, 2, 1, 3]
  [0, 0, 0, 0, 0, 0, 1, 1, 1]
  ((List.range 9).flatMap fun a => (List.range 9).filterMap fun b =>
    if a < b ∧ (b < 6 ∨ 6 ≤ a) then some (a, b) else none)
  [(0, 1), (3, 6), (2, 7), (8, 5)]
  [(0, 4)]
  []

def byCopyLabels : Nat → Nat → Label
  | 0, 0 => ⟨.write, .plain, slot, 10, false⟩
  | 0, 1 => ⟨.read, .plain, slot, 10, false⟩
  | 0, 2 => ⟨.write, .plain, taskCopy, 10, false⟩
  | 0, 3 => ⟨.write, .sc, 2, 1, false⟩
  | 0, 4 => ⟨.write, .plain, slot, 11, false⟩
  | 0, 5 => ⟨.read, .sc, 3, 1, false⟩
  | 1, 0 => ⟨.read, .sc, 2, 1, false⟩
  | 1, 1 => ⟨.read, .plain, taskCopy, 10, false⟩
  | 1, 2 => ⟨.write, .sc, 3, 1, false⟩
  | _, _ => ⟨.fence, .plain, 0, 0, false⟩

/-- The write of pass 0, the copy of the `spawn`, the `spawn`, the write of pass 1, and the join. -/
theorem byCopy_main : Trace (byCopy.toProg.code 0) 6 (byCopyLabels 0) :=
  .visible (.seq .store) <| .silent .seq_skip <|
    .visible (.seq (.load 10)) <| .silent .seq_skip <|
    .visible (.seq .store) <| .silent .seq_skip <|
    .silent (.seq (.seq (.assignAt 0 rfl Nat.one_pos))) <| .silent (.seq .seq_skip) <|
    .visible (.seq (.storeAt 0 rfl Nat.one_pos)) <| .silent .seq_skip <|
    .visible (.seq .store) <| .silent .seq_skip <|
    .visible (.waitAt 0 1 rfl Nat.one_pos) .stop

/-- Task 0 waits for `start 0`, reads its copy, and sets `done 0`. -/
theorem byCopy_task : Trace (byCopy.toProg.code 1) 3 (byCopyLabels 1) := by
  rw [TaskProg.code_succ, TaskProg.taskCode_of_lt (by decide)]
  exact .wait_seq <| .visible (.seq (.load 10)) <| .silent .seq_skip <| .visible .store .stop

def byCopyRun : byCopy.toProg.Run byCopyData.toExecution where
  val i := [10, 10, 10, 1, 11, 1, 1, 10, 1].getD i.val 0
  isRmw _ := false
  idx i := [0, 1, 2, 3, 4, 5, 0, 1, 2].getD i.val 0
  lab := byCopyLabels
  po_iff := by decide
  idx_inj := by decide
  idx_down := by decide
  lab_eq := by decide
  trace
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ => byCopy_main.prefix (by decide +revert)
    | ⟨5, _⟩ => byCopy_main
    | ⟨6, _⟩ | ⟨7, _⟩ => byCopy_task.prefix (by decide +revert)
    | ⟨8, _⟩ => byCopy_task
  rf_val := by decide
  rf_write_read := by
    simp only [Execution.IsWrite, Execution.IsRead]
    decide
  rf_source := by
    simp only [Execution.IsRead]
    decide
  rmw_iff := by decide

-- The model allows this execution, in which task 0 reads 10, the value of its own pass. It has no
-- data race: the fork orders the copy (event 2) before the read (event 7), and task 0 does not
-- touch the slot, which the write of pass 1 (event 4) changes.
#guard byCopyData.check == some (true, false)

end Vx
