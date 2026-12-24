// The Rust twin of enum_payload_read_through_a_reference.vx.
fn id<'a>(a: &'a i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x2 = 6i64;
    let mut o3 = Option::<i64>::Some(*id(&x2));
    let mut m5 = &mut x2;
    *m5 = 1i64;
    match o3 {
        Option::Some(v) => println!("{}", v),
        Option::None => println!("none"),
    }
}
