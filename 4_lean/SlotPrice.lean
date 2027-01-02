/-! Slot price and distillation in a saturated cell. No Mathlib; valid over every linearly ordered field, in particular the reals.
B, N : expected delivered bits and expected attempts per new packet of a policy. Rate of a policy = B / N (bits per slot). -/
open Lean Grind
namespace SlotPrice
variable {F : Type} [Field F] [LE F] [LT F] [Std.LawfulOrderLT F] [Std.IsLinearOrder F] [OrderedRing F]

/-- Bits per slot of a policy that needs N > 0 attempts: B = r * N. -/
def IsRate (B N r : F) : Prop := B = r * N

/-- (i) Regret identity: the rate lost to the optimum w equals the priced regret per attempt. -/
theorem regret_identity (Bs Ns B N w r : F) (h1 : IsRate Bs Ns w) (h2 : IsRate B N r) :
    (w - r) * N = (Bs - w * Ns) - (B - w * N) := by
  unfold IsRate at *; subst h1; subst h2; grind

/-- (ii) A policy is rate-optimal iff it maximizes B - w N at the price w equal to its own rate. -/
theorem optimal_iff (Bs Ns B N w : F) (hN : 0 < N) (r : F) (h1 : IsRate Bs Ns w) (h2 : IsRate B N r) :
    r ≤ w ↔ B - w * N ≤ Bs - w * Ns := by
  unfold IsRate at *; subst h1; subst h2
  constructor
  · intro h
    have : 0 ≤ (w - r) * N := OrderedRing.mul_nonneg (by grind) (by grind)
    grind
  · intro h
    have h' : 0 ≤ (w - r) * N := by grind
    rcases Std.IsLinearOrder.le_total r w with hh | hh
    · exact hh
    · by_cases e : r = w
      · grind
      · have : 0 < (r - w) * N := OrderedRing.mul_pos (by grind) hN
        grind

/-- (iii) Wrong price: a policy optimal at price p loses at most (p - w)(Ns - Np) bits per packet. -/
theorem price_error (Bs Ns Bp Np w p r : F) (h1 : IsRate Bs Ns w) (h2 : IsRate Bp Np r)
    (hp : Bs - p * Ns ≤ Bp - p * Np) : (w - r) * Np ≤ (p - w) * (Ns - Np) := by
  unfold IsRate at *; subst h1; subst h2; grind

/-- (iv) Raising the price never increases attempts. -/
theorem attempts_antitone (B1 N1 B2 N2 p1 p2 : F) (hlt : p1 < p2)
    (h1 : B2 - p1 * N2 ≤ B1 - p1 * N1) (h2 : B1 - p2 * N1 ≤ B2 - p2 * N2) : N2 ≤ N1 := by
  rcases Std.IsLinearOrder.le_total N2 N1 with hh | hh
  · exact hh
  · by_cases e : N2 = N1
    · grind
    · have : 0 < (p2 - p1) * (N2 - N1) := OrderedRing.mul_pos (by grind) (by grind)
      grind

/-- (v) Price update: from any p ≤ w the measured rate of the policy optimal at p is at least p. -/
theorem price_update (Bs Ns Bp Np w p r : F) (hs : 0 < Ns) (hn : 0 < Np) (hpw : p ≤ w)
    (h1 : IsRate Bs Ns w) (h2 : IsRate Bp Np r) (hp : Bs - p * Ns ≤ Bp - p * Np) : p ≤ r := by
  unfold IsRate at *; subst h1; subst h2
  have a : 0 ≤ (w - p) * Ns := OrderedRing.mul_nonneg (by grind) (by grind)
  have b : 0 ≤ (r - p) * Np := by grind
  rcases Std.IsLinearOrder.le_total p r with hh | hh
  · exact hh
  · by_cases e : p = r
    · grind
    · have : 0 < (p - r) * Np := OrderedRing.mul_pos (by grind) hn
      grind

/-- (vi) Own-throughput controllers, two users: each uses its own price r_i, and the cell loses at most the sum of the two price errors. -/
theorem own_prices (b1 n1 b2 n2 c1 m1 c2 m2 w r1 r2 r : F)
    (hs : b1 + b2 = w * (n1 + n2)) (ho : c1 + c2 = r * (m1 + m2))
    (h1 : b1 - r1 * n1 ≤ c1 - r1 * m1) (h2 : b2 - r2 * n2 ≤ c2 - r2 * m2) :
    (w - r) * (m1 + m2) ≤ (r1 - w) * (n1 - m1) + (r2 - w) * (n2 - m2) := by grind

/-- (vii) Distillation: if student scores are within e of the priced scores q, the chosen action loses at most 2e. -/
theorem distill (qs qa ss sa e : F) (h : ss ≤ sa) (h1 : qs - ss ≤ e) (h2 : sa - qa ≤ e) : qs - qa ≤ 2 * e := by grind
end SlotPrice
#print axioms SlotPrice.optimal_iff
#print axioms SlotPrice.own_prices
#print axioms SlotPrice.price_update
