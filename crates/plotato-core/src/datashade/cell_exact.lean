/-- Exact fixed-point division used by `cell_1d` in `bin.wgsl`:
    with `w` the normalised span (`d < w <= 2^32`) and `M = n * 2^64 / w + 1`,
    the high word of `d * M` equals `d * n / w` for every admissible input. -/
theorem cell_exact (d n w : Nat) (hw : 0 < w) (hw32 : w ≤ 2^32) (hd : d < w) :
    d * (n * 2^64 / w + 1) / 2^64 = d * n / w := by
  have hdm := Nat.div_add_mod (n * 2^64) w
  have hr := Nat.mod_lt (n * 2^64) hw
  have hdm2 := Nat.div_add_mod (d * n) w
  have hr2 := Nat.mod_lt (d * n) hw
  generalize hM : n * 2^64 / w = M at *
  generalize hR : n * 2^64 % w = R at *
  generalize hQ : d * n / w = Q at *
  generalize hS : d * n % w = S at *
  -- w * (d * (M+1)) = d*n*2^64 + d*(w - R)
  have key : w * (d * (M + 1)) + d * R = (w * Q + S) * 2^64 + d * w := by
    have : w * (d * (M + 1)) + d * R = d * (w * M + R) + d * w := by
      simp only [Nat.mul_add, Nat.mul_one, Nat.mul_left_comm w d M, Nat.mul_comm w d]
      omega
    rw [this, hdm, hdm2, Nat.mul_assoc]
  have hdw : d * w < 2^64 := by
    have h1 : d * w < w * w := Nat.mul_lt_mul_of_pos_right hd hw
    have h2 : w * w ≤ 2^32 * 2^32 := Nat.mul_le_mul hw32 hw32
    omega
  have hdR : d * R ≤ d * w := Nat.mul_le_mul_left d (Nat.le_of_lt hr)
  apply Nat.div_eq_of_lt_le
  . -- Q * 2^64 ≤ d * (M+1)
    apply Nat.le_of_mul_le_mul_left _ hw
    have e : w * (Q * 2^64) = (w * Q) * 2^64 := by rw [Nat.mul_assoc]
    rw [e]; omega
  . apply Nat.lt_of_mul_lt_mul_left (a := w)
    have e : w * ((Q + 1) * 2^64) = (w * Q + w) * 2^64 := by
      rw [← Nat.mul_assoc, Nat.mul_add, Nat.mul_one]
    rw [e]; omega

#print axioms cell_exact
