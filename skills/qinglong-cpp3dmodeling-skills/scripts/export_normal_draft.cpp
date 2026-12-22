// Read only the position-only quad OBJ written by build_normal_draft.py.
#include "subdiv.hpp"
#include <fstream>

static void exportDraft(const std::string& stem) {
    std::ifstream input(stem + ".obj");
    if (!input) throw std::runtime_error("Missing " + stem + ".obj");
    avatar::Parts parts;
    std::string token;
    int base = 1;
    while (input >> token) {
        if (token == "o") {
            std::string name;
            if (!(input >> name) || (!parts.empty() && parts.back().faces.empty()))
                throw std::runtime_error("Unexpected draft object");
            if (!parts.empty()) base += parts.back().num();
            parts.push_back(avatar::Mesh{name});
        } else if (token == "v" && !parts.empty()) {
            avatar::V p;
            if (!(input >> p.x >> p.y >> p.z)) throw std::runtime_error("Invalid draft vertex");
            parts.back().add(p * 1000.0);
        } else if (token == "f" && !parts.empty()) {
            avatar::Quad q;
            for (int& index : q) {
                if (!(input >> index) || index < base || index - base >= parts.back().num())
                    throw std::runtime_error("Invalid draft quad");
                index -= base;
            }
            parts.back().quad(q[0], q[1], q[2], q[3]);
        } else {
            throw std::runtime_error("Unexpected draft record");
        }
    }
    if (parts.size() < 2 || parts.back().faces.empty())
        throw std::runtime_error("Incomplete normal draft");
    avatar::writeGLB(stem + ".glb", parts);
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--refined") {
            exportDraft("build/normal_draft/refined");
            return 0;
        }
        if (argc != 1) throw std::runtime_error("Usage: export_normal_draft [--refined]");
        exportDraft("build/normal_draft/seed");
        exportDraft("build/normal_draft/sculpt");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
