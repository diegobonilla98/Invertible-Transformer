import Init

namespace ConflictMatching

structure Edge (V : Type u) where
  left : V
  right : V

variable {V : Type u} {W : Type v} {S : Type w}

def Contains (e : Edge V) (x : V) : Prop := x = e.left ∨ x = e.right

def Conflict (e f : Edge V) : Prop := ∃ x, Contains e x ∧ Contains f x

def Wins (score : Edge V → S) (outranks : S → S → Prop) (e : Edge V) : Prop :=
  ∀ f, f ≠ e → Conflict e f → outranks (score e) (score f)

theorem winners_disjoint (score : Edge V → S) (outranks : S → S → Prop)
    (strict : ∀ a b, outranks a b → ¬ outranks b a) (e f : Edge V) (different : e ≠ f)
    (win_e : Wins score outranks e) (win_f : Wins score outranks f) : ¬ Conflict e f := by
  intro common
  cases common with
  | intro x shared =>
    cases shared with
    | intro ex fx =>
      have forward : outranks (score e) (score f) := win_e f (fun equal => different equal.symm) ⟨x, ex, fx⟩
      have reverse : outranks (score f) (score e) := win_f e different ⟨x, fx, ex⟩
      exact strict (score e) (score f) forward reverse

def ThresholdActive (high eligible blocks : Edge V → Prop) (e : Edge V) : Prop :=
  eligible e ∧ (¬ high e → ∀ f, Conflict e f → high f → ¬ blocks f)

theorem threshold_routes_disjoint (high eligible blocks : Edge V → Prop) [DecidablePred high]
    (eligible_blocks : ∀ e, eligible e → blocks e)
    (high_separate : ∀ e f, e ≠ f → high e → high f → ¬ Conflict e f)
    (low_separate : ∀ e f, e ≠ f → ¬ high e → ¬ high f → ¬ Conflict e f)
    (e f : Edge V) (different : e ≠ f)
    (active_e : ThresholdActive high eligible blocks e) (active_f : ThresholdActive high eligible blocks f) :
    ¬ Conflict e f := by
  intro common
  cases (inferInstance : Decidable (high e)) with
  | isTrue high_e =>
    cases (inferInstance : Decidable (high f)) with
    | isTrue high_f => exact high_separate e f different high_e high_f common
    | isFalse high_f =>
      have swapped : Conflict f e := by
        cases common with
        | intro i shared => exact ⟨i, shared.2, shared.1⟩
      exact active_f.2 high_f e swapped high_e (eligible_blocks e active_e.1)
  | isFalse high_e =>
    cases (inferInstance : Decidable (high f)) with
    | isTrue high_f => exact active_e.2 high_e f common high_f (eligible_blocks f active_f.1)
    | isFalse high_f => exact low_separate e f different high_e high_f common

variable [DecidableEq V]

def update (e : Edge V) (action : W × W → W × W) (x : V → W) (i : V) : W :=
  if i = e.left then (action (x e.left, x e.right)).1
  else if i = e.right then (action (x e.left, x e.right)).2
  else x i

theorem update_outside (edge : Edge V) (action : W × W → W × W) (x : V → W) (i : V)
    (outside : ¬ Contains edge i) : update edge action x i = x i := by
  have left : i ≠ edge.left := fun equal => outside (Or.inl equal)
  have right : i ≠ edge.right := fun equal => outside (Or.inr equal)
  simp [update, left, right]

theorem update_depends_on_pair (edge : Edge V) (action : W × W → W × W) (x y : V → W) (i : V)
    (inside : Contains edge i) (left : x edge.left = y edge.left) (right : x edge.right = y edge.right) :
    update edge action x i = update edge action y i := by
  cases inside with
  | inl equal => simp [update, equal, left, right]
  | inr equal => simp [update, equal, left, right]

theorem disjoint_updates_commute (e f : Edge V) (a b : W × W → W × W) (x : V → W)
    (separate : ¬ Conflict e f) : update e a (update f b x) = update f b (update e a x) := by
  funext i
  have e_left : ¬ Contains f e.left := fun h => separate ⟨e.left, Or.inl rfl, h⟩
  have e_right : ¬ Contains f e.right := fun h => separate ⟨e.right, Or.inr rfl, h⟩
  have f_left : ¬ Contains e f.left := fun h => separate ⟨f.left, h, Or.inl rfl⟩
  have f_right : ¬ Contains e f.right := fun h => separate ⟨f.right, h, Or.inr rfl⟩
  by_cases in_e : Contains e i
  · have out_f : ¬ Contains f i := fun in_f => separate ⟨i, in_e, in_f⟩
    rw [update_outside f b (update e a x) i out_f]
    exact update_depends_on_pair e a (update f b x) x i in_e
      (update_outside f b x e.left e_left) (update_outside f b x e.right e_right)
  · rw [update_outside e a (update f b x) i in_e]
    by_cases in_f : Contains f i
    · exact (update_depends_on_pair f b (update e a x) x i in_f
        (update_outside e a x f.left f_left) (update_outside e a x f.right f_right)).symm
    · rw [update_outside f b x i in_f, update_outside f b (update e a x) i in_f, update_outside e a x i in_e]

#print axioms winners_disjoint
#print axioms threshold_routes_disjoint
#print axioms disjoint_updates_commute

end ConflictMatching
