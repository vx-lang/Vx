// The Rust twin of write_a_field_through_a_shared_reference_to_a_mut_reference.vx.
struct FancyNum {
    num: i64,
}

fn main() {
    let mut fancy = FancyNum { num: 5 };
    let fancy_ref = &(&mut fancy);
    (**fancy_ref).num = 6;
    println!("{}", (**fancy_ref).num);
}
