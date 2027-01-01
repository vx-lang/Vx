import VxMemoryModel.ReleaseSequence

/-!
# The last drop of an `Arc` and the last drop of a `Weak`

`stdlib/std/sync/arc.vx` keeps two counts in each block. A clone of an `Arc` adds 1 to the strong
count with a relaxed read-modify-write, and a drop takes 1 away with a release one. The last drop
runs an acquire fence and then drops the value. It also releases the implicit weak count of its
`Arc`. A `Weak` pointer does not change the strong count. `Weak::upgrade` adds 1 to the strong
count with a compare-and-swap loop, only when that count is not 0.

The last `Arc` or `Weak` takes 1 from the weak count with a release read-modify-write. The drop
that takes the weak count to 0 runs an acquire fence and then frees the block.

`arc_last_drop_hb_value_drop` shows that each event before another `Arc` drop happens before
each event after the acquire fence of the last `Arc` drop, so the drop of the value does not race
with its uses. `arc_last_weak_drop_hb_free` is the same result for the weak count, so the free of
the block does not race with the drop of the value. `upgrade_before_last_drop` shows that the
write of a successful `Weak::upgrade` cannot follow the write of the last `Arc` drop that takes
the strong count to 0. So an upgrade never brings an `Arc` back after the value has dropped.
-/

namespace Vx.Execution

open Relation Classical

variable {X : Execution}

/-- On a count, each event before a release decrement happens before each event after the
acquire fence of the last decrement. The clones and drops between the two form a release
sequence. -/
private theorem last_drop_hb_fence (wf : X.WellFormed) (hc : X.Consistent) (ho : X.CoOrder)
    (hfin : X.Finite) {x : Nat} {val : X.E → Int}
    (hrmw : ∀ y, X.IsWrite y → X.loc y = x → (∃ a, X.co a y) → ∃ r, X.rmw r y)
    (hsrc : ∀ r y, X.rmw r y → X.loc y = x → X.loc r = x ∧ ∃ s, X.rf s r)
    (hval : ∀ w r, X.rf w r → val w = val r)
    (hlive : ∀ r y, X.rmw r y → X.loc r = x → val r ≠ 0)
    {rd wd : X.E} (hd : X.rmw rd wd) (hdx : X.loc wd = x) (hdrel : X.IsRelease wd)
    {rl wl f : X.E} (hl : X.rmw rl wl) (hlx : X.loc wl = x) (hl1 : val rl = 1)
    (hl0 : val wl = val rl - 1) (hne : wd ≠ wl)
    (hlf : X.po rl f) (hf : X.IsFence f) (hfa : X.IsAcquire f)
    {a b : X.E} (ha : a = wd ∨ X.po a wd) (hb : f = b ∨ X.po f b) : X.hb a b := by
  have reach := rmw_chain_of_co wf hc ho hfin hrmw hsrc
  obtain ⟨-, hdw, -, hda⟩ := wf.rmw_atomic rd wd hd
  obtain ⟨-, hlw, hra, -⟩ := wf.rmw_atomic rl wl hl
  obtain ⟨hrx, y, hy⟩ := hsrc rl wl hl hlx
  have hloc : X.loc rl = X.loc wl := hrx.trans hlx.symm
  -- `wd` comes before `wl` in `co`. Otherwise a read-modify-write reads the 0 that `wl` wrote.
  have hco : X.co wd wl := by
    rcases ho.total wd wl hdw hlw (hdx.trans hlx.symm) hne with h | h
    · exact h
    · obtain ⟨c, r, hr, hrc⟩ := (reach wl wd hdx h).exists_first
      have hrx' : X.loc r = x := ((wf.rf_write_read wl r hr).2.2).symm.trans hlx
      exact absurd (by rw [← hval wl r hr, hl0, hl1]; rfl) (hlive r c hrc hrx')
  rcases rmw_between wf hc ho hy hl hloc hco with rfl | hdy
  · exact hb_of_release_sequence ha hdw hdrel hda (Or.inl rfl) hy hra hlf hf hfa hb
  · have hyx : X.loc y = x := (wf.rf_write_read y rl hy).2.2.trans hrx
    exact hb_of_release_sequence ha hdw hdrel hda (Or.inr (reach wd y hyx hdy)) hy hra hlf hf
      hfa hb

/-- Each use of the value of an `Arc` before another drop happens before each event after the
acquire fence of the last drop, so the drop of the value does not race with the use. -/
theorem arc_last_drop_hb_value_drop (wf : X.WellFormed) (hc : X.Consistent) (ho : X.CoOrder)
    (hfin : X.Finite) {x : Nat} {val : X.E → Int}
    (hrmw : ∀ y, X.IsWrite y → X.loc y = x → (∃ a, X.co a y) → ∃ r, X.rmw r y)
    (hsrc : ∀ r y, X.rmw r y → X.loc y = x → X.loc r = x ∧ ∃ s, X.rf s r)
    (hval : ∀ w r, X.rf w r → val w = val r)
    (hlive : ∀ r y, X.rmw r y → X.loc r = x → val r ≠ 0)
    {rd wd : X.E} (hd : X.rmw rd wd) (hdx : X.loc wd = x) (hdrel : X.IsRelease wd)
    {rl wl f : X.E} (hl : X.rmw rl wl) (hlx : X.loc wl = x) (hl1 : val rl = 1)
    (hl0 : val wl = val rl - 1) (hne : wd ≠ wl)
    (hlf : X.po rl f) (hf : X.IsFence f) (hfa : X.IsAcquire f)
    {a b : X.E} (ha : a = wd ∨ X.po a wd) (hb : f = b ∨ X.po f b) : X.hb a b :=
  last_drop_hb_fence wf hc ho hfin hrmw hsrc hval hlive hd hdx hdrel hl hlx hl1 hl0 hne hlf
    hf hfa ha hb

/-- Each event before a release decrement of the weak count, such as the drop of the value,
happens before each event after the acquire fence of the last weak decrement. So the free of the
block does not race with the drop of the value or with a use of the value. -/
theorem arc_last_weak_drop_hb_free (wf : X.WellFormed) (hc : X.Consistent) (ho : X.CoOrder)
    (hfin : X.Finite) {x : Nat} {val : X.E → Int}
    (hrmw : ∀ y, X.IsWrite y → X.loc y = x → (∃ a, X.co a y) → ∃ r, X.rmw r y)
    (hsrc : ∀ r y, X.rmw r y → X.loc y = x → X.loc r = x ∧ ∃ s, X.rf s r)
    (hval : ∀ w r, X.rf w r → val w = val r)
    (hlive : ∀ r y, X.rmw r y → X.loc r = x → val r ≠ 0)
    {rd wd : X.E} (hd : X.rmw rd wd) (hdx : X.loc wd = x) (hdrel : X.IsRelease wd)
    {rl wl f : X.E} (hl : X.rmw rl wl) (hlx : X.loc wl = x) (hl1 : val rl = 1)
    (hl0 : val wl = val rl - 1) (hne : wd ≠ wl)
    (hlf : X.po rl f) (hf : X.IsFence f) (hfa : X.IsAcquire f)
    {a b : X.E} (ha : a = wd ∨ X.po a wd) (hb : f = b ∨ X.po f b) : X.hb a b :=
  last_drop_hb_fence wf hc ho hfin hrmw hsrc hval hlive hd hdx hdrel hl hlx hl1 hl0 hne hlf
    hf hfa ha hb

/-- A `Weak::upgrade` that succeeds is a read-modify-write of the strong count. Its write comes
before the write of the last `Arc` drop that takes the strong count to 0 in `co`. So an upgrade
cannot follow that drop and bring the value back. -/
theorem upgrade_before_last_drop (wf : X.WellFormed) (hc : X.Consistent) (ho : X.CoOrder)
    (hfin : X.Finite) {x : Nat} {val : X.E → Int}
    (hrmw : ∀ y, X.IsWrite y → X.loc y = x → (∃ a, X.co a y) → ∃ r, X.rmw r y)
    (hsrc : ∀ r y, X.rmw r y → X.loc y = x → X.loc r = x ∧ ∃ s, X.rf s r)
    (hval : ∀ w r, X.rf w r → val w = val r)
    (hlive : ∀ r y, X.rmw r y → X.loc r = x → val r ≠ 0)
    {rd wd ru wu : X.E} (hd : X.rmw rd wd) (hdx : X.loc wd = x) (hd0 : val wd = 0)
    (hu : X.rmw ru wu) (hux : X.loc wu = x) (hne : wu ≠ wd) : X.co wu wd := by
  have reach := rmw_chain_of_co wf hc ho hfin hrmw hsrc
  obtain ⟨-, hdw, -, -⟩ := wf.rmw_atomic rd wd hd
  obtain ⟨-, huw, -, -⟩ := wf.rmw_atomic ru wu hu
  rcases ho.total wu wd huw hdw (hux.trans hdx.symm) hne with h | h
  · exact h
  · obtain ⟨c, r, hr, hrc⟩ := (reach wd wu hux h).exists_first
    have hrx : X.loc r = x := ((wf.rf_write_read wd r hr).2.2).symm.trans hdx
    exact absurd (by rw [← hval wd r hr, hd0]) (hlive r c hrc hrx)

end Vx.Execution
