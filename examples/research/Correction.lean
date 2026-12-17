import Std

/- For residual r = y - incumbent, correction d = candidate - incumbent.
   Integer coordinates allow a common fixed-point scale. No float or
   generalization claims. C and Q can aggregate any matched rows. -/
namespace RigorML

theorem reduction (r d : Int) :
    r * r - (r - d) * (r - d) = 2 * (r * d) - d * d := by
  simp only [Int.sub_mul, Int.mul_sub]
  rw [Int.mul_comm d r]
  omega

theorem strict_gain (cross energy : Int) :
    0 < 2 * cross - energy ↔ energy < 2 * cross := by
  omega

theorem safe_under_error (cross energy crossHat energyHat tol : Int)
    (hc : crossHat - tol ≤ cross) (he : energy ≤ energyHat + tol)
    (margin : 3 * tol < 2 * crossHat - energyHat) :
    0 < 2 * cross - energy := by
  omega

#print axioms reduction
#print axioms strict_gain
#print axioms safe_under_error
end RigorML
