//! Some Windows D3D12 drivers sample an all-zero 8 × 4 RGBA8 tile as a solid colour.
//! Keep the top-left texel of every such tile nonzero in the upload alone. The atlas
//! starts with a full upload and partial writes use the same absolute row coordinates.

pub(super) const TILE_HEIGHT: usize = 4;
const TILE_WIDTH: usize = 8;

/// Change one hidden colour bit only when the whole texel is zero. Work a few tiles
/// at a time so mapped GPU memory gets a single sequential write and is never read.
pub(super) fn copy_tile_tops(dst: &mut wgpu::WriteOnly<'_, [u8]>, line: &[u8]) {
    const CHUNK: usize = 32 * TILE_WIDTH * 4;
    let mut scratch = [0; CHUNK];
    for (i, src) in line.chunks(CHUNK).enumerate() {
        let bytes = &mut scratch[..src.len()];
        bytes.copy_from_slice(src);
        for pixel in bytes.as_chunks_mut::<4>().0.iter_mut().step_by(TILE_WIDTH) {
            if *pixel == [0; 4] {
                pixel[0] = 1;
            }
        }
        let start = i * CHUNK;
        dst.slice(start..start + bytes.len()).copy_from_slice(bytes);
    }
}
