// The Rust twin of two_blocks_of_a_loop_body_declare_variables_with_one_name.vx.
fn main() {
    let mut x: Vec<i64> = Vec::new();
    x.push(1);
    let mut y: Vec<i64> = Vec::new();
    y.push(2);
    let mut a = &y[0];
    let mut b = &y[0];
    let mut c = &y[0];
    for i in 0..3 {
        if i > 0 {
            let t = a;
            b = t;
        }
        if i > 1 {
            let t = &y[0];
            c = t;
        }
        a = &x[0];
    }
    x.push(5);
    println!("{}", *c);
}
