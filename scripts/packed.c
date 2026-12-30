// cc -std=c99 -O3 scripts/packed.c -o replay
// ./replay models/packed/scan_4b_50v.ns < test-images.raw > predictions.raw
// Input: consecutive 784-byte MNIST images. Output: one byte per class ID.
// Fixed routing scratch is shared across the batch. Define BATCH=1 to
// process one image at a time. Only h persists per image between updates.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifndef BATCH
#define BATCH 256
#endif
enum { D = 784, HEADER = 28 };
static int offset(int k) { return k % 2 ? -(k + 1) / 2 : k / 2; }
static int wrap(int k) { return (k % 28 + 28) % 28; }
static int fifth(int k) { return k < 0 ? -((-k + 2) / 5) : (k + 2) / 5; }

static void form(const uint8_t *model, int view, int phase, int16_t *a) {
    int bits = model[3], sx = offset(view % 7), sy = offset(view / 7 % 3);
    int dx = offset(view / 21 % 3), dy = offset(view / 63);
    memset(a, 0, sizeof(int16_t) * D);
    for (int i = 0; i < D; i++) {
        int w = 0;
        for (int b = 0; b < bits; b++) {
            int z = i * bits + b;
            w |= ((model[HEADER + z / 8] >> (z % 8)) & 1) << b;
        }
        int x = i % 28, y = i / 28;
        for (int j = 0; j < phase; j++) {
            x = (x + 20 * y) % 28;
            y = (y + 11 * x) % 28;
        }
        x = wrap(x + dx + fifth((y - 14) * sx));
        y = wrap(y + dy + fifth((x - 14) * sy));
        for (int u = -1; u <= 1; u++)
            for (int v = -1; v <= 1; v++)
                a[28 * wrap(y + v) + wrap(x + u)] += w;
    }
}

int main(int argc, char **argv) {
    uint8_t model[HEADER + 392 + 1], pred[BATCH];
    static uint8_t images[BATCH][D];
    FILE *fp = argc == 2 ? fopen(argv[1], "rb") : NULL;
    if (!fp)
        return 1;
    size_t len = fread(model, 1, sizeof model, fp);
    fclose(fp);
    if (len < HEADER || memcmp(model, "NS1", 3) || model[3] < 2 || model[3] > 4 ||
        len != HEADER + 98u * model[3] || (model[27] & 224))
        return 2;
    int n = 0;
    for (int v = 0; v < 189; v++)
        n += 10 * ((model[4 + v / 8] >> (v % 8)) & 1);
    if (!n)
        return 3;
    size_t size;
    while ((size = fread(images, 1, sizeof images, stdin)) != 0) {
        if (size % D)
            return 4;
        int32_t h[BATCH] = {0};
        int16_t rows[2][D], delta[D];
        int t = 0;
        for (int v = 0; v < 189; v++) {
            if (!((model[4 + v / 8] >> (v % 8)) & 1))
                continue;
            for (int phase = 0; phase < 10; phase++, t++) {
                form(model, v, phase, rows[t % 2]);
                if (!t)
                    continue;
                for (int j = 0; j < D; j++)
                    delta[j] = rows[1 - t % 2][j] - rows[t % 2][j];
                for (size_t i = 0; i < size / D; i++) {
                    int32_t d = 0;
                    for (int j = 0; j < D; j++)
                        d += delta[j] * images[i][j];
                    int64_t z = (int64_t)h[i] + (int64_t)n * d + 1;
                    if (z > INT32_MAX)
                        return 5;
                    h[i] = z > 0 ? (int32_t)z : 0;
                }
            }
        }
        for (size_t i = 0; i < size / D; i++)
            pred[i] = (uint8_t)(h[i] % 10);
        if (fwrite(pred, 1, size / D, stdout) != size / D)
            return 6;
    }
    return ferror(stdin) || ferror(stdout);
}
