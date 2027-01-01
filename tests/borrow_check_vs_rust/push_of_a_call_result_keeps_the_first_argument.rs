// The Rust twin of push_of_a_call_result_keeps_the_first_argument.vx.
fn first<'a, 'b>(a: &'a i64, b: &'b i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x2 = 7i64;
    let mut x3 = 3i64;
    let mut w4 = Vec::<&i64>::new();
    w4.push(first(&x3, &x2));
    x3 = (w4.len() as i64);
    println!("{}", w4.len());
}
