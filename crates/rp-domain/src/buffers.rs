use crate::error::DomainError;

pub const MAX_IMAGE_WIDTH: usize = 1920;
pub const MAX_IMAGE_HEIGHT: usize = 1200;
pub const MAX_KEYPOINTS: usize = 2048;
pub const MAX_MATCHES: usize = 2048;
pub const MAX_POINTS_3D: usize = 8192;
pub const MAX_APRILTAGS: usize = 64;
pub const MAX_ICP_ITERATIONS: usize = 60;
pub const MAX_RANSAC_ITERATIONS: usize = 256;
pub const MAX_IMU_SAMPLES_PER_FRAME: usize = 512;
pub const MAX_LOG_RECORD_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct BoundedVec<T> {
    data: Vec<T>,
    max_cap: usize,
}

impl<T> BoundedVec<T> {
    #[must_use]
    pub fn with_capacity(max_cap: usize) -> Self {
        Self {
            data: Vec::with_capacity(max_cap),
            max_cap,
        }
    }

    pub fn push(&mut self, value: T) -> Result<(), DomainError> {
        if self.data.len() >= self.max_cap {
            return Err(DomainError::CapacityExceeded {
                capacity: self.max_cap,
            });
        }
        debug_assert_eq!(self.data.capacity(), self.max_cap);
        self.data.push(value);
        Ok(())
    }

    pub fn clear(&mut self) {
        self.data.clear();
        debug_assert_eq!(self.data.capacity(), self.max_cap);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.max_cap
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.data.truncate(new_len);
    }

    pub fn sort_by<F>(&mut self, compare: F)
    where
        F: FnMut(&T, &T) -> std::cmp::Ordering,
    {
        self.data.sort_unstable_by(compare);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayImageBuf {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl GrayImageBuf {
    pub fn new(width: usize, height: usize) -> Result<Self, DomainError> {
        validate_dimensions(width, height)?;
        let len = width
            .checked_mul(height)
            .ok_or(DomainError::InvalidImageDimensions {
                width,
                height,
                max_width: MAX_IMAGE_WIDTH,
                max_height: MAX_IMAGE_HEIGHT,
            })?;
        Ok(Self {
            width,
            height,
            pixels: vec![0_u8; len],
        })
    }

    pub fn from_pixels(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self, DomainError> {
        validate_dimensions(width, height)?;
        let expected = width * height;
        if pixels.len() != expected {
            return Err(DomainError::ImageBufferLengthMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn copy_from_slice(&mut self, src: &[u8]) -> Result<(), DomainError> {
        let expected = self.width * self.height;
        if src.len() != expected {
            return Err(DomainError::ImageBufferLengthMismatch {
                expected,
                actual: src.len(),
            });
        }
        self.pixels.copy_from_slice(src);
        Ok(())
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.pixels
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.pixels.capacity() * size_of::<u8>()
    }

    #[inline]
    #[must_use]
    pub fn get_unchecked_bounds(&self, x: usize, y: usize) -> u8 {
        debug_assert!(x < self.width && y < self.height);
        self.pixels[y * self.width + x]
    }
}

pub fn validate_dimensions(width: usize, height: usize) -> Result<(), DomainError> {
    if width == 0 || height == 0 || width > MAX_IMAGE_WIDTH || height > MAX_IMAGE_HEIGHT {
        return Err(DomainError::InvalidImageDimensions {
            width,
            height,
            max_width: MAX_IMAGE_WIDTH,
            max_height: MAX_IMAGE_HEIGHT,
        });
    }
    Ok(())
}
