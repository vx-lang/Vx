// The Rust twin of store_into_one_of_two_vectors.vx.
fn put<'a, 'b>(a: &mut Vec<&'a i64>, b: &mut Vec<&'b i64>, x: &'a i64) {
    a.push(x);
    let _ = b.len();
}

fn main() {
    let mut x = 1i64;
    let mut a: Vec<&i64> = Vec::new();
    let mut b: Vec<&i64> = Vec::new();
    put(&mut a, &mut b, &x);
    x = 2;
    println!("{} {}", b.len(), x);
}
