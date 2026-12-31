// The Rust twin of the_left_operand_grows_a_vector_that_the_right_operand_reads.vx.
fn grow(v: &mut Vec<i64>) -> i64 {
    for i in 0i64..1000i64 {
        v.push(i);
    }
    0
}

fn main() {
    let mut v: Vec<i64> = Vec::new();
    v.push(7);
    let r = &v[0];
    let s = grow(&mut v) + *r;
    std::process::exit(s as i32);
}
