// The Rust twin of push_to_a_vector_inside_the_argument_of_a_write_method_on_its_element.vx.
struct Text {
    len: i64,
}

impl Text {
    fn push_str(&mut self, k: i64) {
        self.len = self.len + k;
    }
}

fn main() {
    let mut v: Vec<Text> = Vec::new();
    v.push(Text { len: 7 });
    v[0].push_str(if true {
        v.push(Text { len: 3 });
        6
    } else {
        6
    });
    println!("{}", v.len());
}
