import Init

namespace SharedSummary

structure Layer (I : Type u) (V : Type v) (M : Type w) where
  broadcast : (I → V) → M
  update : I → V → M → V

variable {I : Type u} {V : Type v} {M : Type w}

def step (layer : Layer I V M) (state : I → V) : I → V :=
  fun token => layer.update token (state token) (layer.broadcast state)

def run : List (Layer I V M) → (I → V) → (I → V)
  | [], state => state
  | layer :: rest, state => run rest (step layer state)

def transcript : List (Layer I V M) → (I → V) → List M
  | [], _ => []
  | layer :: rest, state => layer.broadcast state :: transcript rest (step layer state)

def receive (token : I) : List (Layer I V M) → V → List M → V
  | layer :: rest, state, message :: messages =>
      receive token rest (layer.update token state message) messages
  | _, state, _ => state

theorem receive_correct (layers : List (Layer I V M)) (state : I → V) (token : I) :
    receive token layers (state token) (transcript layers state) = run layers state token := by
  induction layers generalizing state with
  | nil => rfl
  | cons layer _rest ih => exact ih (step layer state)

theorem receiver_collision (layers : List (Layer I V M)) (x y : I → V) (token : I)
    (same_token : x token = y token) (same_transcript : transcript layers x = transcript layers y) :
    run layers x token = run layers y token := by
  rw [← receive_correct layers x token, ← receive_correct layers y token, same_token, same_transcript]

#print axioms receive_correct
#print axioms receiver_collision

end SharedSummary
