// The Rust twin of push_of_an_if_whose_condition_reads_a_mut_reference.vx.
fn main() {
    let mut x1 = 1i64;
    let mut x2 = 2i64;
    let mut c3 = true;
    let mut m5 = &mut c3;
    let mut w4 = Vec::<&i64>::new();
    w4.push(if *m5 { &x1 } else { &x2 });
    *m5 = false;
    println!("{}", w4.len());
}
