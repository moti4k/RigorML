import Std

/- The watch update for integral gain x / d, margin m / d and stake b / s.
   Its numerator is s * (d + m) + b * (x - m).
   Also applies to sums of gains and margins on equally weighted branches.
   No probability, floating-point implementation or independence claim here. -/
namespace RigorML

theorem positive_factor (x d m b s : Int)
    (hd : 0 < d) (hm : 0 ≤ m) (hx : -d ≤ x)
    (hb : 0 ≤ b) (hs : b < s) :
    0 < s * (d + m) + b * (x - m) := by
  have bound := Int.mul_le_mul_of_nonneg_left (show -(d + m) ≤ x - m by omega) hb
  rw [Int.mul_neg] at bound
  have strict := Int.mul_lt_mul_of_pos_right hs (show 0 < d + m by omega)
  omega

theorem no_growth_under_null (total target b capital : Int)
    (h : total ≤ target) (hb : 0 ≤ b) :
    capital + b * (total - target) ≤ capital := by
  have hle := Int.mul_le_mul_of_nonneg_left (show total - target ≤ 0 by omega) hb
  rw [Int.mul_zero] at hle
  omega

#print axioms positive_factor
#print axioms no_growth_under_null
end RigorML
