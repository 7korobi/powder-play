// The implicit-pressure reference solver (T15): incompressible APIC on a staggered grid, several liquids, the pressure
// solved each step. The solver itself is scripts/implicit-pressure/mac-apic.mjs, which the prototype's page and checks
// read as one text; this is its entry in the library, typed by mac-apic.d.mts.
export { createSimulation } from '../../../../scripts/implicit-pressure/mac-apic.mjs';
export type { ImplicitDiagnostics, ImplicitOptions, ImplicitSimulation } from '../../../../scripts/implicit-pressure/mac-apic.mjs';
