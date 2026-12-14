---------------------------- MODULE SpawnCapture ----------------------------
(***************************************************************************)
(* How a task takes a local of one pass of a loop, in `lowerTask` of       *)
(* src/dialect/VxLowering.cpp.                                             *)
(*                                                                         *)
(* A `tasks` block runs a loop of N passes. The loop has one stack slot    *)
(* for its local. Each pass writes its own value into the slot, and then   *)
(* a `spawn` starts a task that moves or copies the local. The task runs   *)
(* at any later time: it reads the value, and then drops it. The end of    *)
(* the block joins each task.                                              *)
(*                                                                         *)
(* The `spawn` copies the slot into the task. With JoinEachPass, the task  *)
(* borrows the local, gets the address of the slot, and writes the local. *)
(* Then the pass joins the task before the next pass writes the slot, as a *)
(* `let h = spawn` and `h.join()` in the loop body do. The pass must see   *)
(* the write. The task drops nothing that it borrows.                      *)
(*                                                                         *)
(* `Bug` names one mistake to put into the lowering. run_tlc.py checks     *)
(* that TLC finds each one. "none" is the lowering of the compiler.        *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS
    N,             \* the number of passes of the loop
    JoinEachPass,  \* TRUE: the task borrows the local, and each pass joins its task
    Bug

Passes == 0..(N - 1)
NoValue == N  \* a value that no pass writes

VARIABLES
    pass,     \* the pass of the loop, or N after the loop
    step,     \* where the code of the pass is: "write", "spawn", "join" or "next"
    slot,     \* the value in the slot of the local
    written,  \* TRUE: a task wrote the local in the slot in this pass
    env,      \* for each task: the value that its `spawn` copied, or NoValue
    addr,     \* for each task: TRUE when its `spawn` gave it the address of the slot
    pc,       \* for each task: "not started", "ready", "read" or "done"
    seen,     \* for each task: the value that it read
    dropped,  \* for each value: how many times a task or the block dropped it
    ended     \* TRUE: the block joined each task, and dropped what nothing moved

vars == <<pass, step, slot, written, env, addr, pc, seen, dropped, ended>>

Init ==
    /\ pass = 0
    /\ step = "write"
    /\ slot = NoValue
    /\ written = FALSE
    /\ env = [t \in Passes |-> NoValue]
    /\ addr = [t \in Passes |-> FALSE]
    /\ pc = [t \in Passes |-> "not started"]
    /\ seen = [t \in Passes |-> NoValue]
    /\ dropped = [v \in Passes |-> 0]
    /\ ended = FALSE

-----------------------------------------------------------------------------
(* The code of the block.                                                  *)

\* The `let` of the local: the slot gets the value of this pass.
Write ==
    /\ pass < N /\ step = "write"
    /\ slot' = pass
    /\ written' = FALSE
    /\ step' = "spawn"
    /\ UNCHANGED <<pass, env, addr, pc, seen, dropped, ended>>

\* The old lowering gave the task the address of the slot when the task read a field of the
\* local that it moved. A lowering that copies too much copies a local that the task borrows.
TakesTheAddress ==
    IF JoinEachPass THEN Bug # "copy_a_borrowed_local" ELSE Bug = "address_of_a_reused_slot"

Spawn ==
    /\ pass < N /\ step = "spawn"
    /\ env' = [env EXCEPT ![pass] = IF TakesTheAddress THEN NoValue ELSE slot]
    /\ addr' = [addr EXCEPT ![pass] = TakesTheAddress]
    /\ pc' = [pc EXCEPT ![pass] = "ready"]
    /\ step' = IF JoinEachPass THEN "join" ELSE "next"
    /\ UNCHANGED <<pass, slot, written, seen, dropped, ended>>

\* `h.join()` in the loop body waits for the task of this pass. The mistake waits for the task
\* of the next pass, which has not started.
Joined == IF Bug = "a_join_waits_for_a_later_task" THEN pass + 1 ELSE pass

Join ==
    /\ pass < N /\ step = "join"
    /\ Joined \in Passes /\ pc[Joined] = "done"
    /\ step' = "next"
    /\ UNCHANGED <<pass, slot, written, env, addr, pc, seen, dropped, ended>>

Next_ ==
    /\ pass < N /\ step = "next"
    /\ pass' = pass + 1
    /\ step' = "write"
    /\ UNCHANGED <<slot, written, env, addr, pc, seen, dropped, ended>>

\* The end of the block joins each task. A borrowed local is dropped by the block, once for
\* each pass, at the end of its pass.
End ==
    /\ pass = N /\ ~ended
    /\ \A t \in Passes : pc[t] = "done"
    /\ ended' = TRUE
    /\ dropped' = IF JoinEachPass THEN [v \in Passes |-> dropped[v] + 1] ELSE dropped
    /\ UNCHANGED <<pass, step, slot, written, env, addr, pc, seen>>

-----------------------------------------------------------------------------
(* A task.                                                                 *)

\* The task reads the value: from its environment, or through the address of the slot.
Read(t) ==
    /\ pc[t] = "ready"
    /\ seen' = [seen EXCEPT ![t] = IF addr[t] THEN slot ELSE env[t]]
    /\ pc' = [pc EXCEPT ![t] = "read"]
    /\ UNCHANGED <<pass, step, slot, written, env, addr, dropped, ended>>

\* A task that moved the local drops what it read. A task that borrowed the local writes it:
\* the write reaches the slot only through its address.
Drop(t) ==
    /\ pc[t] = "read"
    /\ dropped' = IF ~JoinEachPass /\ seen[t] \in Passes
                  THEN [dropped EXCEPT ![seen[t]] = @ + 1] ELSE dropped
    /\ written' = (written \/ (JoinEachPass /\ addr[t]))
    /\ pc' = [pc EXCEPT ![t] = "done"]
    /\ UNCHANGED <<pass, step, slot, env, addr, seen, ended>>

\* Nothing changes. A block that waits for ever does this, and TheBlockEnds catches it.
Stutter == UNCHANGED vars

Next ==
    \/ Write \/ Spawn \/ Join \/ Next_ \/ End \/ Stutter
    \/ \E t \in Passes : Read(t) \/ Drop(t)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

-----------------------------------------------------------------------------
(* What must hold.                                                         *)

TypeOK ==
    /\ pass \in 0..N
    /\ step \in {"write", "spawn", "join", "next"}
    /\ slot \in Passes \cup {NoValue}
    /\ written \in BOOLEAN
    /\ env \in [Passes -> Passes \cup {NoValue}]
    /\ addr \in [Passes -> BOOLEAN]
    /\ pc \in [Passes -> {"not started", "ready", "read", "done"}]
    /\ seen \in [Passes -> Passes \cup {NoValue}]
    /\ dropped \in [Passes -> 0..N]
    /\ ended \in BOOLEAN

\* Each task sees the value of its own pass.
EachTaskSeesItsPass ==
    \A t \in Passes : pc[t] \in {"read", "done"} => seen[t] = t

\* The block drops nothing twice, and at its end it dropped each value once.
EachValueIsDroppedOnce ==
    /\ \A v \in Passes : dropped[v] <= 1
    /\ ended => \A v \in Passes : dropped[v] = 1

\* After the join of a borrowing task, the pass sees what the task wrote.
TheJoinSeesTheWrite ==
    JoinEachPass /\ pass < N /\ step = "next" => written

\* The block ends.
TheBlockEnds == <>ended
=============================================================================
