// The Rust twin of a_call_in_the_value_of_a_let_stores_into_the_outer_variable_of_its_name.vx.
fn keep<'a>(out: &mut Vec<&'a i64>, x: &'a i64) {
    out.push(x);
}

fn main() {
    let mut v: Vec<i64> = Vec::new();
    v.push(1);
    let w = 5i64;
    let mut h: Vec<&i64> = Vec::new();
    h.push(&w);
    let q = &v[0];
    if true {
        let h = if true {
            keep(&mut h, q);
            5i64
        } else {
            6i64
        };
        println!("{}", h);
    }
    v.push(2);
    std::process::exit(*h[1] as i32);
}
