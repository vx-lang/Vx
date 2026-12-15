// The Rust twin of extend_a_struct_with_a_reference_to_itself.vx.
struct Bag {
    items: Vec<i64>,
}

impl Bag {
    fn extend(&mut self, other: &Bag) {
        for i in 0..other.items.len() {
            self.items.push(other.items[i]);
        }
    }
}

fn main() {
    let mut b = Bag { items: Vec::new() };
    b.items.push(1);
    b.extend(&b);
    println!("{}", b.items.len());
}
