import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

/**
 * Exact copy of GameWorld.bfsFromTarget (same queue order, so identical tie-breaking).
 * Usage: java BfsTable.java in.bin out.bin
 *   in.bin : int32 width, int32 height, int32 symmetry, then width*height bytes of walls (index x + width*y)
 *   out.bin: int8[2][N][N] = direction (engine ordinal) from source toward target, -1 if unreachable,
 *            laid out as [chirality][target][source].
 */
public class BfsTable {
    // Direction ordinals: N, NE, E, SE, S, SW, W, NW, CENTER
    static final int[] DX = {0, 1, 1, 1, 0, -1, -1, -1, 0};
    static final int[] DY = {1, 1, 0, -1, -1, -1, 0, 1, 0};
    static final int N_ = 0, NE = 1, E_ = 2, SE = 3, S_ = 4, SW = 5, W_ = 6, NW = 7, CENTER = 8;
    static int w, h, sym;
    static boolean[] walls;

    static int fromDelta(int dx, int dy) {
        for (int d = 0; d < 9; d++) if (DX[d] == dx && DY[d] == dy) return d;
        throw new RuntimeException();
    }

    static int flip(int d) { // GameWorld.flipDirBySymmetry; symmetry ordinals ROTATIONAL=0, HORIZONTAL=1, VERTICAL=2
        int dx = DX[d], dy = DY[d];
        if (sym == 1) dy = -dy;
        else if (sym == 2) dx = -dx;
        else { dx = -dx; dy = -dy; }
        return fromDelta(dx, dy);
    }

    static boolean onMap(int x, int y) { return x >= 0 && x < w && y >= 0 && y < h; }

    public static void main(String[] args) throws IOException {
        ByteBuffer in = ByteBuffer.wrap(Files.readAllBytes(Paths.get(args[0]))).order(ByteOrder.LITTLE_ENDIAN);
        w = in.getInt(); h = in.getInt(); sym = in.getInt();
        int n = w * h;
        walls = new boolean[n];
        for (int i = 0; i < n; i++) walls[i] = in.get() != 0;
        byte[] out = new byte[2 * n * n];
        Arrays.fill(out, (byte) -1);
        int[] order = {N_, E_, S_, W_, NE, SE, SW, NW};
        int[] queue = new int[n];
        for (int chir = 0; chir < 2; chir++) {
            int[] corners = chir == 0 ? new int[]{CENTER, N_, NE, E_}
                    : new int[]{flip(CENTER), flip(N_), flip(NE), flip(E_)};
            boolean[] valid = new boolean[n];
            for (int i = 0; i < n; i++) {
                int x = i % w, y = i / w;
                boolean ok = true;
                for (int c : corners) {
                    int cx = x + DX[c], cy = y + DY[c];
                    if (!onMap(cx, cy) || walls[cx + w * cy]) { ok = false; break; }
                }
                valid[i] = ok;
            }
            for (int target = 0; target < n; target++) {
                int base = (chir * n + target) * n;
                int head = 0, tail = 0;
                queue[tail++] = target;
                out[base + target] = (byte) CENTER;
                while (head < tail) {
                    int cur = queue[head++];
                    int x = cur % w, y = cur / w;
                    for (int d : order) {
                        int use = chir == 1 ? flip(d) : d;
                        int nx = x + DX[use], ny = y + DY[use];
                        if (!onMap(nx, ny)) continue; // fails the corner check in the engine as well
                        int nb = nx + w * ny;
                        if (out[base + nb] != -1) continue;
                        if (valid[nb]) {
                            out[base + nb] = (byte) ((use + 4) % 8);
                            queue[tail++] = nb;
                        }
                    }
                }
            }
        }
        Files.write(Paths.get(args[1]), out);
    }
}
