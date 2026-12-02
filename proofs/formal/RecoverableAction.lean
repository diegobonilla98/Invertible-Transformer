import Init

namespace RecoverableAction

structure Model (E : Type u) (B : Type v) (G : Type w) where
  act : G → E → E
  baseAct : G → B → B
  inv : G → G
  actLeft : ∀ g x, act (inv g) (act g x) = x
  actRight : ∀ g x, act g (act (inv g) x) = x
  baseLeft : ∀ g z, baseAct (inv g) (baseAct g z) = z
  observe : E → B
  select : B → G
  equivariant : ∀ g x, observe (act g x) = baseAct g (observe x)

variable {E : Type u} {B : Type v} {G : Type w}

def Image (observe : E → B) := { z : B // ∃ x : E, observe x = z }

def Injective (f : E → B) := ∀ ⦃x y : E⦄, f x = f y → x = y

def Surjective (f : E → B) := ∀ y : B, ∃ x : E, f x = y

def Bijective (f : E → B) := Injective f ∧ Surjective f

variable (d : Model E B G)

def observeImage (x : E) : Image d.observe := ⟨d.observe x, ⟨x, rfl⟩⟩

def transport (x : E) : E := d.act (d.select (d.observe x)) x

def baseTransport (z : B) : B := d.baseAct (d.select z) z

theorem observe_transport (x : E) :
    d.observe (transport d x) = baseTransport d (d.observe x) :=
  d.equivariant (d.select (d.observe x)) x

def baseTransportImage (z : Image d.observe) : Image d.observe :=
  ⟨baseTransport d z.val, by
    cases z.property with
    | intro x hx =>
      refine ⟨transport d x, ?_⟩
      rw [observe_transport d x, hx]⟩

theorem image_value_eq (z z' : Image d.observe) (h : z.val = z'.val) : z = z' := by
  cases z with
  | mk value proof =>
    cases z' with
    | mk value' proof' =>
      cases h
      rfl

theorem observeImage_transport (x : E) :
    observeImage d (transport d x) = baseTransportImage d (observeImage d x) := by
  apply image_value_eq d
  exact observe_transport d x

def moveBack (z : Image d.observe) (y : E) : E :=
  d.act (d.inv (d.select z.val)) y

theorem fibre_preimage (z : Image d.observe) (y : E)
    (h : baseTransportImage d z = observeImage d y) :
    observeImage d (moveBack d z y) = z ∧ transport d (moveBack d z y) = y := by
  let g := d.select z.val
  let x := moveBack d z y
  have hact : d.act g x = y := d.actRight g y
  have hbase : d.baseAct g z.val = d.observe y := congrArg Subtype.val h
  have hstat : d.baseAct g (d.observe x) = d.baseAct g z.val := by
    rw [← d.equivariant g x, hact, hbase]
  have hx : d.observe x = z.val := by
    calc
      d.observe x = d.baseAct (d.inv g) (d.baseAct g (d.observe x)) :=
        (d.baseLeft g (d.observe x)).symm
      _ = d.baseAct (d.inv g) (d.baseAct g z.val) := congrArg (d.baseAct (d.inv g)) hstat
      _ = z.val := d.baseLeft g z.val
  constructor
  · exact image_value_eq d (observeImage d x) z hx
  · have hresult : d.act (d.select (d.observe x)) x = y := by
      rw [hx]
      exact hact
    exact hresult

def inverseTransport (baseInverse : Image d.observe → Image d.observe) (y : E) : E :=
  moveBack d (baseInverse (observeImage d y)) y

theorem inverse_left (baseInverse : Image d.observe → Image d.observe)
    (hl : ∀ z, baseInverse (baseTransportImage d z) = z) (x : E) :
    inverseTransport d baseInverse (transport d x) = x := by
  unfold inverseTransport
  rw [observeImage_transport d x, hl]
  exact d.actLeft (d.select (d.observe x)) x

theorem inverse_right (baseInverse : Image d.observe → Image d.observe)
    (hr : ∀ z, baseTransportImage d (baseInverse z) = z) (y : E) :
    transport d (inverseTransport d baseInverse y) = y :=
  (fibre_preimage d (baseInverse (observeImage d y)) y (hr (observeImage d y))).2

theorem injective_iff : Injective (transport d) ↔ Injective (baseTransportImage d) := by
  constructor
  · intro hinj z z' h
    cases z.property with
    | intro x hx =>
      have hobs : observeImage d x = z := image_value_eq d (observeImage d x) z hx
      have htarget : baseTransportImage d z' = observeImage d (transport d x) := by
        rw [observeImage_transport d x, hobs, h]
      have hp := fibre_preimage d z' (transport d x) htarget
      have hforward : moveBack d z' (transport d x) = x := hinj hp.2
      have hz := hp.1
      rw [hforward, hobs] at hz
      exact hz
  · intro hinj x y h
    have hbase : baseTransportImage d (observeImage d x) =
        baseTransportImage d (observeImage d y) := by
      rw [← observeImage_transport d x, ← observeImage_transport d y, h]
    have hobs : d.observe x = d.observe y := congrArg Subtype.val (hinj hbase)
    have hselect : d.select (d.observe x) = d.select (d.observe y) := congrArg d.select hobs
    have hact : d.act (d.select (d.observe x)) x = d.act (d.select (d.observe y)) y := h
    rw [← hselect] at hact
    have hback := congrArg (d.act (d.inv (d.select (d.observe x)))) hact
    rw [d.actLeft, d.actLeft] at hback
    exact hback

theorem surjective_iff : Surjective (transport d) ↔ Surjective (baseTransportImage d) := by
  constructor
  · intro hsurj z
    cases z.property with
    | intro y hy =>
      cases hsurj y with
      | intro x hx =>
        refine ⟨observeImage d x, ?_⟩
        rw [← observeImage_transport d x, hx]
        exact image_value_eq d (observeImage d y) z hy
  · intro hsurj y
    cases hsurj (observeImage d y) with
    | intro z hz =>
      exact ⟨moveBack d z y, (fibre_preimage d z y hz).2⟩

theorem bijective_iff : Bijective (transport d) ↔ Bijective (baseTransportImage d) := by
  constructor
  · intro h
    exact ⟨(injective_iff d).mp h.1, (surjective_iff d).mp h.2⟩
  · intro h
    exact ⟨(injective_iff d).mpr h.1, (surjective_iff d).mpr h.2⟩

#print axioms fibre_preimage
#print axioms inverse_left
#print axioms inverse_right
#print axioms bijective_iff

end RecoverableAction
