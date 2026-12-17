// The Rust twin of match_on_an_enum_while_a_copy_of_a_mut_reference_to_it_is_in_use.vx.
enum Xyz {
    A,
    B,
}

fn main() {
    let mut e = Xyz::A;
    let f = &mut e;
    let g = f;
    match e {
        Xyz::A => println!("a"),
        Xyz::B => println!("b"),
    };
    *g = Xyz::B;
}
