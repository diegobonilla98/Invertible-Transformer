namespace IncidenceCharacters

inductive Endpoint where
  | first
  | second
  | absent
  deriving DecidableEq

def plus : Endpoint → Int
  | .first => 1
  | .second => 1
  | .absent => 0

def minus : Endpoint → Int
  | .first => 1
  | .second => -1
  | .absent => 0

def label (edge : Nat × Nat) (i : Nat) : Endpoint :=
  if i = edge.1 then .first else if i = edge.2 then .second else .absent

def alignment (a b : Endpoint) : Int := plus a * plus b + minus a * minus b

theorem cancel (a b : Endpoint) :
    alignment a b = if a = b ∧ a ≠ .absent then 2 else 0 := by
  cases a <;> cases b <;> decide

def contribution (edge : Nat × Nat) (i j : Nat) : Int :=
  alignment (label edge i) (label edge j)

theorem offDiagonal (edge : Nat × Nat) (i j : Nat) (different : i ≠ j) :
    contribution edge i j = 0 := by
  by_cases ia : i = edge.1
  · by_cases ja : j = edge.1
    · exact False.elim (different (ia.trans ja.symm))
    · by_cases jb : j = edge.2
      · simp only [contribution, label, if_pos ia, if_neg ja, if_pos jb]; decide
      · simp only [contribution, label, if_pos ia, if_neg ja, if_neg jb]; decide
  · by_cases ib : i = edge.2
    · by_cases ja : j = edge.1
      · simp only [contribution, label, if_neg ia, if_pos ib, if_pos ja]; decide
      · by_cases jb : j = edge.2
        · exact False.elim (different (ib.trans jb.symm))
        · simp only [contribution, label, if_neg ia, if_pos ib, if_neg ja, if_neg jb]; decide
    · by_cases ja : j = edge.1
      · simp only [contribution, label, if_neg ia, if_neg ib, if_pos ja]; decide
      · by_cases jb : j = edge.2
        · simp only [contribution, label, if_neg ia, if_neg ib, if_neg ja, if_pos jb]; decide
        · simp only [contribution, label, if_neg ia, if_neg ib, if_neg ja, if_neg jb]; decide

theorem diagonal (edge : Nat × Nat) (i : Nat) :
    contribution edge i i = (if i = edge.1 ∨ i = edge.2 then 2 else 0) := by
  by_cases ia : i = edge.1
  · simp only [contribution, label, if_pos ia, if_pos (Or.inl ia)]; decide
  · by_cases ib : i = edge.2
    · simp only [contribution, label, if_neg ia, if_pos ib, if_pos (Or.inr ib)]; decide
    · have none : ¬ (i = edge.1 ∨ i = edge.2) := fun h => h.elim ia ib
      simp only [contribution, label, if_neg ia, if_neg ib, if_neg none]; decide

def gram (i j : Nat) : List (Nat × Nat) → Int
  | [] => 0
  | edge :: rest => contribution edge i j + gram i j rest

def doubleDegree (i : Nat) : List (Nat × Nat) → Int
  | [] => 0
  | edge :: rest => (if i = edge.1 ∨ i = edge.2 then 2 else 0) + doubleDegree i rest

theorem gramOffDiagonal (i j : Nat) (different : i ≠ j) (edges : List (Nat × Nat)) :
    gram i j edges = 0 := by
  induction edges with
  | nil => rfl
  | cons edge rest ih => simp only [gram, offDiagonal edge i j different, ih]; decide

theorem gramDiagonal (i : Nat) (edges : List (Nat × Nat)) :
    gram i i edges = doubleDegree i edges := by
  induction edges with
  | nil => rfl
  | cons edge rest ih => simp only [gram, doubleDegree, diagonal edge i, ih]

def crossAlignment (a b : Endpoint) : Int := plus a * minus b + minus a * plus b

def endpointSign (a : Endpoint) : Int := if a = .second then -1 else 1

theorem crossAlignment_factor (a b : Endpoint) :
    crossAlignment a b = endpointSign a * alignment a b := by
  cases a <;> cases b <;> decide

theorem crossOffDiagonal (edge : Nat × Nat) (i j : Nat) (different : i ≠ j) :
    crossAlignment (label edge i) (label edge j) = 0 := by
  have ordinary : alignment (label edge i) (label edge j) = 0 := offDiagonal edge i j different
  rw [crossAlignment_factor, ordinary]
  cases (label edge i) <;> decide

theorem crossDiagonal (edge : Nat × Nat) (i : Nat) :
    crossAlignment (label edge i) (label edge i) =
      (if i = edge.1 then 2 else if i = edge.2 then -2 else 0) := by
  by_cases ia : i = edge.1
  · simp only [label, if_pos ia]; decide
  · by_cases ib : i = edge.2
    · simp only [label, if_neg ia, if_pos ib]; decide
    · simp only [label, if_neg ia, if_neg ib]; decide

def gramCoefficients (cross : Bool) (i j : Nat) (edges : List (Nat × Nat)) : List Int :=
  edges.map (fun edge => if cross then crossAlignment (label edge i) (label edge j) else contribution edge i j)

theorem gramCoefficients_offDiagonal (cross : Bool) (i j : Nat) (different : i ≠ j)
    (edges : List (Nat × Nat)) :
    gramCoefficients cross i j edges = edges.map (fun _ => 0) := by
  induction edges with
  | nil => rfl
  | cons edge rest ih =>
      have tail := ih
      cases cross with
      | false =>
          simp [gramCoefficients] at tail
          simp [gramCoefficients, List.map, offDiagonal edge i j different, tail]
      | true =>
          simp [gramCoefficients] at tail
          simp [gramCoefficients, List.map, crossOffDiagonal edge i j different, tail]

theorem gramCoefficients_crossDiagonal (i : Nat) (edges : List (Nat × Nat)) :
    gramCoefficients true i i edges =
      edges.map (fun edge => if i = edge.1 then 2 else if i = edge.2 then -2 else 0) := by
  induction edges with
  | nil => rfl
  | cons edge rest ih =>
      have tail := ih
      simp [gramCoefficients] at tail
      simp [gramCoefficients, List.map, crossDiagonal edge i, tail]

#print axioms gramOffDiagonal
#print axioms gramDiagonal
#print axioms gramCoefficients_offDiagonal
#print axioms gramCoefficients_crossDiagonal

end IncidenceCharacters
