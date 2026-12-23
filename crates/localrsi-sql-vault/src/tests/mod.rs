//! Tests that need the mixed fixture of spec `04`, section 4.2. It has a temporal and an entity
//! table in one schema, which the public constructor refuses (VLT-02).

mod anatomy;
mod fixture;
#[path = "../../tests/common/generator.rs"]
mod generator;
mod matrix;
mod policy;
mod postgres;
mod properties;
mod roles;
mod rules;
