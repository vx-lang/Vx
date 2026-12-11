# std::bigint: integers and fractions of any size

`std::bigint` has `BigInt`, an integer of any size, and `Rational`, a fraction of two `BigInt`s.
The next steps of the solver need them. Simplex works with exact fractions, and the queries of vxc
have terms `mod 2^64`, which need numbers above 64 bits. The source is `stdlib/std/bigint.vx`.

## Use it

<!-- vx-doctest: run -->

```vx
import std::bigint;
import std::string;

fn main() -> i32 {
  // 2^64 - 1, the largest u64, and its square.
  let max = BigInt::from_u64(18446744073709551615u64);
  let square = max.mul(&max);
  println!("square = {}", square.to_string().as_c_str());
  // Division rounds toward zero, as / and % do on i64.
  let (q, r) = BigInt::from_i64(-7i64).div_rem(&BigInt::from_i64(2i64));
  println!("-7 / 2 = {} remainder {}", q.to_string().as_c_str(), r.to_string().as_c_str());
  // The remainder of rem_euclid is never negative, as `mod` in SMT-LIB.
  let m = BigInt::from_i64(-7i64).rem_euclid(&BigInt::from_i64(2i64));
  println!("-7 mod 2 = {}", m.to_string().as_c_str());
  // Fractions stay in lowest terms.
  let third = Rational::new(&BigInt::from_i64(1i64), &BigInt::from_i64(3i64));
  let sixth = Rational::new(&BigInt::from_i64(1i64), &BigInt::from_i64(6i64));
  println!("1/3 + 1/6 = {}", third.add(&sixth).to_string().as_c_str());
  return 0;
}
```

It prints:

```text
square = 340282366920938463426481119284349108225
-7 / 2 = -3 remainder -1
-7 mod 2 = 1
1/3 + 1/6 = 1/2
```

## BigInt

A `BigInt` that fits in an `i64` is that `i64`, with no memory of its own. A larger `BigInt` is a
sign and a magnitude. The magnitude is a `Vec<u32>` of *limbs*, the digits of the number in base
2^32, lowest limb first.

- Most numbers of the solver are small. Two small numbers add, subtract, multiply and divide in an
  `i128`, and their GCD comes from a `u64`. The result is small again when it fits.
- A limb is 32 bits. So a limb times a limb, plus two more limbs, is at most 2^64 - 1, and fits in
  a `u64`. `mul` needs that room for the carry and the sum so far.
- A number that fits in an `i64` is always small, and the top limb of a larger number is never
  zero. So each number has one form.

The operations:

- **`add` and `sub`** work limb by limb, with a carry or a borrow, as on paper.
- **`mul`** multiplies each limb of one number by each limb of the other. It takes time in
  proportion to the product of the two lengths.
- **`div_rem`** gives the quotient and the remainder, rounded toward zero, as `/` and `%` do on
  `i64`. A divisor of one limb uses short division. A longer divisor uses Algorithm D of Knuth (The
  Art of Computer Programming, volume 2, section 4.3.1). That algorithm guesses each digit of the
  quotient from the top limbs, and corrects the guess. Knuth proves that a guess is at most 2 too
  high. An assert checks that the code lowers each guess at most twice.
- **`div_euclid` and `rem_euclid`** give a remainder that is never negative, as `div` and `mod` do
  in SMT-LIB.
- **`gcd`** uses the algorithm of Euclid: it replaces `(a, b)` with `(b, a mod b)` until `b` is 0.
- **`to_string`** and `from_c_str` change a number to decimal text and back. The text goes in groups
  of 9 digits, because 10^9 is the largest power of 10 that fits in one limb.

## Rational

A `Rational` is a numerator and a denominator. `Rational::new` divides both by their GCD, and makes
the denominator positive. So each fraction has one form, and two equal fractions have the same
numerator and denominator. `add`, `sub`, `mul` and `div` give a result in that form. `floor` and
`ceil` give the integers below and above, which branch-and-bound will need.

## Tests

`tests/backend/pass/std_bigint.vx` checks `BigInt` against numbers that Python computed: each step
of long division, negative numbers, and 300 pairs of random numbers.
`tests/backend/pass/std_bigint_rationals.vx` checks `Rational`.
