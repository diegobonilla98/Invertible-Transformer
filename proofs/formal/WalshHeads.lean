import Init

namespace WalshHeads

inductive Two where
  | first
  | second
  deriving DecidableEq

def entryTwo (row column : Two) : Int :=
  match row, column with
  | .second, .second => -1
  | _, _ => 1

def productTwo (a b : Two) : Int :=
  entryTwo a .first * entryTwo .first b +
  entryTwo a .second * entryTwo .second b

theorem twoOrthogonal (a b : Two) :
    productTwo a b = if a = b then 2 else 0 := by
  cases a <;> cases b <;> rfl

inductive Four where
  | first
  | second
  | third
  | fourth
  deriving DecidableEq

def entryFour (row column : Four) : Int :=
  match row, column with
  | .second, .second | .second, .fourth => -1
  | .third, .third | .third, .fourth => -1
  | .fourth, .second | .fourth, .third => -1
  | _, _ => 1

def productFour (a b : Four) : Int :=
  entryFour a .first * entryFour .first b +
  entryFour a .second * entryFour .second b +
  entryFour a .third * entryFour .third b +
  entryFour a .fourth * entryFour .fourth b

theorem fourOrthogonal (a b : Four) :
    productFour a b = if a = b then 4 else 0 := by
  cases a <;> cases b <;> rfl

#print axioms twoOrthogonal
#print axioms fourOrthogonal

end WalshHeads
