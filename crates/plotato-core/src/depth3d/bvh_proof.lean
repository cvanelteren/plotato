/-- One-axis conservative bound used by BVH traversal: if a leaf interval passes
    the epsilon overlap test, every enclosing node interval passes it too. -/
theorem node_overlap_of_leaf (nlo nhi llo lhi qlo qhi e : Int)
    (h1 : nlo ≤ llo) (h2 : lhi ≤ nhi) (h : llo ≤ qhi + e ∧ qlo ≤ lhi + e) :
    nlo ≤ qhi + e ∧ qlo ≤ nhi + e := by omega

/-- Binary BVH tree storing primitive elements at its leaves. -/
inductive Bvh (α : Type) where
  | leaf : α → Bvh α
  | node : Bvh α → Bvh α → Bvh α

/-- Flatten all leaf primitives in left-to-right traversal order. -/
def Bvh.items {α} : Bvh α → List α
  | .leaf a => [a]
  | .node l r => l.items ++ r.items

/-- Pruned BVH query using node predicate `hitN` and leaf predicate `hitL`. -/
def Bvh.query {α} (hitN : Bvh α → Bool) (hitL : α → Bool) : Bvh α → List α
  | .leaf a => if hitL a then [a] else []
  | .node l r => if hitN (.node l r) then l.query hitN hitL ++ r.query hitN hitL else []

/-- A conservative node test never drops a cutter: traversal equals the linear filter. -/
theorem Bvh.query_eq_filter {α} (hitN : Bvh α → Bool) (hitL : α → Bool)
    (cons : ∀ t : Bvh α, ∀ a ∈ t.items, hitL a = true → hitN t = true) (t : Bvh α) :
    t.query hitN hitL = t.items.filter hitL := by
  induction t with
  | leaf a => by_cases h : hitL a <;> simp [query, items, h]
  | node l r ihl ihr =>
    by_cases h : hitN (.node l r) = true
    . simp [query, items, h, ihl, ihr]
    . have : ∀ a ∈ (Bvh.node l r).items, ¬ hitL a = true := fun a ha hh => h (cons _ a ha hh)
      have e : (Bvh.node l r).items.filter hitL = [] := List.filter_eq_nil_iff.mpr this
      rw [e]; simp [query, h]

#print axioms node_overlap_of_leaf
#print axioms Bvh.query_eq_filter
