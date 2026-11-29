/* lmc: C/C++ implementation (deployment). Placeholder entry point until the codec is
 * ported (TASKS section 4); it exists so the build and its reproducibility can be checked. */

#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        printf("lmc %s\n", LMC_VERSION);
        return 0;
    }
    fprintf(stderr, "lmc: error: the C/C++ codec is not implemented yet; use `python -m lmc`\n");
    return 1;
}
