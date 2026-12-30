// Literal integer replay. Compile with cc -std=c99 -O3 scripts/neuron.c -o neuron-c
// Pass the model path as argv[1] and one or more raw 28 x 28 byte images on stdin.
// Output lines contain the predicted digit and the final voltage.
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { W = 28, N = W*W, BATCH = 256 };
typedef struct {
    int a, b, dx, dy, sx, sy, divisor, side, binary, connected;
    int64_t bias, gain;
    int16_t w[N];
} Model;

static int load(FILE *fp, Model *m) {
    uint8_t buf[16 + N + 1];
    size_t size = fread(buf, 1, sizeof buf, fp);
    if (size < 16 || ferror(fp)) return 0;
    m->binary = !memcmp(buf, "N1b1", 4);
    if (m->binary ? size != 16+N/8 : size != 16+N || memcmp(buf,"N1v1",4)) return 0;
    m->a = buf[4];  m->b = buf[5];
    m->dx = buf[6]; m->dy = buf[7];
    m->sx = buf[8]; m->sy = buf[9];
    m->divisor = buf[10]; m->side = buf[11];
    m->bias = buf[12] + 256*buf[13] + 65536*buf[14] + 16777216LL*buf[15];
    if (buf[15] >= 128) m->bias -= 4294967296LL;
    int64_t views = (2LL*m->dx+1)*(2*m->dy+1)*(2*m->sx+1)*(2*m->sy+1);
    if (m->a >= W || m->b >= W || !m->divisor || m->side > 5 || views > 1000 ||
        (m->side ? m->bias != 0 : (views != 1 || m->binary))) return 0;
    m->gain = m->side ? 9*20*m->side*m->side*views : 10;
    m->connected = 0;
    for (int i = 0; i < N; i++) {
        if (m->binary) {
            m->w[i] = (buf[16+i/8] >> (i%8)) & 1;
            m->connected += m->w[i];
        } else {
            int v = buf[16+i];
            m->w[i] = !m->side && v >= 128 ? v-256 : v;
        }
    }
    return 1;
}

static int center_first(int k) { return k%2 ? -(k+1)/2 : k/2; }
static int wrap(int k) { return (k % W + W) % W; }
static int nearest(int k, int d) {
    k += d/2;
    return k >= 0 ? k/d : -((-k+d-1)/d);
}

// No image-dependent routing. A clock and the same fixed wires feed every image.
static void addresses(const Model *m, int phase, int view, int ox, int oy, uint16_t *p) {
    int sx = center_first(view % (2*m->sx+1)); view /= 2*m->sx+1;
    int sy = center_first(view % (2*m->sy+1)); view /= 2*m->sy+1;
    int dx = center_first(view % (2*m->dx+1)); view /= 2*m->dx+1;
    int dy = center_first(view);
    int used = 0;
    for (int i = 0; i < N; i++) {
        if (m->binary && !m->w[i]) continue;
        int x = i%W, y = i/W;
        for (int j = 0; j < phase; j++) {
            x = (x + m->a*y) % W;
            y = (y + m->b*x) % W;
        }
        x = wrap(x + dx + nearest((y-14)*sx,m->divisor));
        y = wrap(y + dy + nearest((x-14)*sy,m->divisor));
        p[used++] = W*wrap(y+oy) + wrap(x+ox);
    }
}

// An independent scalar h per image. No saved logit, winning index or previous input.
static int64_t tick(const Model *m, const uint8_t *x, const uint16_t *p,
                    int sign, int64_t h) {
    int64_t charge = m->side ? 1 : m->bias;
    if (m->binary) {
        for (int i = 0; i < m->connected; i++) charge += x[p[i]];
    } else {
        for (int i = 0; i < N; i++) charge += m->w[i] * x[p[i]];
    }
    h += sign * m->gain * charge + 1;
    return h > 0 ? h : 0;
}

static void classify(const Model *m, uint8_t images[][N], size_t count) {
    int64_t states[BATCH] = {0};
    uint16_t p[N];
    int area = m->side*m->side;
    int width = area ? 2*area : 1;
    int steps = area ? (int)m->gain/9 : 9;
    for (int t = 0; t < steps; t++) {
        int sign = 1, phase = t, view = 0, dx = 0, dy = 0;
        if (area) {
            int first = 1 + m->side/2 - m->side;
            sign = t%width < area ? -1 : 1;
            phase = t/width%10;
            view = t/width/10;
            dx = first + t%area/m->side;
            dy = first + t%m->side;
        }
        addresses(m,phase,view,dx,dy,p);
        for (size_t i = 0; i < count; i++) {
            states[i] = tick(m,images[i],p,sign,states[i]);
        }
    }
    for (size_t i = 0; i < count; i++) {
        printf("%d %" PRId64 "\n",(int)(states[i]/width%10),states[i]);
    }
}

int main(int argc, char **argv) {
    Model model;
    FILE *file = argc == 2 ? fopen(argv[1], "rb") : NULL;
    if (!file || !load(file,&model)) {
        if (file) fclose(file);
        fputs("Expected a valid .n1 model path.\n",stderr);
        return 1;
    }
    fclose(file);
    static uint8_t images[BATCH][N];
    size_t size;
    while ((size = fread(images,1,sizeof images,stdin)) > 0) {
        if (size%N) {
            fputs("Incomplete 28 by 28 image.\n",stderr);
            return 1;
        }
        classify(&model,images,size/N);
    }
    return ferror(stdin) || ferror(stdout);
}
