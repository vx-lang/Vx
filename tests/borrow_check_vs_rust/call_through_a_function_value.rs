// The Rust twin of call_through_a_function_value.vx.
fn first<'a>(a: &'a Vec<i64>, _key: &i64) -> &'a Vec<i64> {
    a
}

fn main() {
    let v = vec![3i64];
    let mut k = 3i64;
    let f: for<'a, 'b> fn(&'a Vec<i64>, &'b i64) -> &'a Vec<i64> = first;
    let r = f(&v, &k);
    k = 7;
    println!("{} {}", r.len(), k);
}
