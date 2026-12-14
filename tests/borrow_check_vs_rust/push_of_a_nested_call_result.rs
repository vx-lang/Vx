// The Rust twin of push_of_a_nested_call_result.vx.
fn first<'a, 'b>(a: &'a i64, b: &'b i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x1 = 7i64;
    let mut x2 = 7i64;
    let mut x3 = 3i64;
    let mut w4 = Vec::<&i64>::new();
    w4.push(first(first(&x2, &x1), &x3));
    x3 = (w4.len() as i64);
    println!("{}", w4.len());
}
