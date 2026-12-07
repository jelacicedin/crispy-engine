import std;
import Vector;

int main() {
    Vector a(3);
    a[0] = 1;
    a[1] = 2;
    a[2] = 3;
    Vector b(2);
    b[0] = 10;
    b[1] = 20;

    std::cout << "before:  a at " << &a[0] << "  b at " << &b[0] << "\n";

    a = std::move(b); // move assignment

    std::cout << "after:   a at " << &a[0] << "  size " << a.size() << "\n";
    std::cout << "values:  " << a[0] << " " << a[1] << "\n";
    std::cout << "b size:  " << b.size() << " (should be 0)\n";

    // self-move: tricky one -- a and a are the same object.
    // must still leave a in a valid state
    a = std::move(a);
    std::cout << "self-move: a size " << a.size() << "\n";

    // a and b destruct at the end: no crash = no double-free
    return 0;
}
