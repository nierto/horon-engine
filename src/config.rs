//! config.rs - Configuration for in-memory horon-engine storage.
//!
//! Options for:
//! - Hyperbolic space dimensionality
//! - Advisory capacity / cache sizing
//! - Sarkar embedding scale factor τ

use std::fmt::{self, Debug, Formatter};
use g_math::fixed_point::Q64_64 as FixedPoint;

/// Configuration for in-memory HTT storage.
#[derive(Clone)]
pub struct HTTStorageConfig {
    /// Dimension of the hyperbolic space (default: 4; structural placement uses 2).
    pub dimension: usize,
    /// Advisory maximum in-memory nodes (reported in stats; store grows unbounded).
    pub max_memory_nodes: usize,
    /// Advisory cache size (reported in stats).
    pub cache_size: usize,
    /// Sarkar embedding scale factor τ (zero = use default of 1.0).
    pub tau: FixedPoint,
}

impl HTTStorageConfig {
    /// Create a new HTT storage configuration.
    pub fn new(dimension: usize, max_memory_nodes: usize, cache_size: usize) -> Self {
        Self {
            dimension,
            max_memory_nodes,
            cache_size,
            tau: FixedPoint::from_int(0),
        }
    }
}

impl Default for HTTStorageConfig {
    fn default() -> Self {
        Self {
            dimension: 4,
            max_memory_nodes: 1000,
            cache_size: 100,
            tau: FixedPoint::from_int(0),
        }
    }
}

impl Debug for HTTStorageConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("HTTStorageConfig")
            .field("dimension", &self.dimension)
            .field("max_memory_nodes", &self.max_memory_nodes)
            .field("cache_size", &self.cache_size)
            .field("tau", &self.tau)
            .finish()
    }
}

/// Builder for HTT storage configuration.
pub struct HTTStorageConfigBuilder {
    config: HTTStorageConfig,
}

impl HTTStorageConfigBuilder {
    /// Create a new builder with defaults.
    pub fn new() -> Self {
        Self {
            config: HTTStorageConfig::default(),
        }
    }

    /// Set the dimension.
    pub fn dimension(mut self, dimension: usize) -> Self {
        self.config.dimension = dimension;
        self
    }

    /// Set the advisory maximum in-memory nodes.
    pub fn max_memory_nodes(mut self, max_memory_nodes: usize) -> Self {
        self.config.max_memory_nodes = max_memory_nodes;
        self
    }

    /// Set the advisory cache size.
    pub fn cache_size(mut self, cache_size: usize) -> Self {
        self.config.cache_size = cache_size;
        self
    }

    /// Set the Sarkar embedding scale factor τ (zero = use default of 1.0).
    pub fn tau(mut self, tau: FixedPoint) -> Self {
        self.config.tau = tau;
        self
    }

    /// Build the configuration.
    pub fn build(self) -> HTTStorageConfig {
        self.config
    }
}

impl Default for HTTStorageConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = HTTStorageConfig::default();

        assert_eq!(config.dimension, 4);
        assert_eq!(config.max_memory_nodes, 1000);
        assert_eq!(config.cache_size, 100);
    }

    #[test]
    fn test_config_builder() {
        let config = HTTStorageConfigBuilder::new()
            .dimension(8)
            .max_memory_nodes(2000)
            .cache_size(200)
            .tau(FixedPoint::from_int(2))
            .build();

        assert_eq!(config.dimension, 8);
        assert_eq!(config.max_memory_nodes, 2000);
        assert_eq!(config.cache_size, 200);
        assert_eq!(config.tau, FixedPoint::from_int(2));
    }
}
