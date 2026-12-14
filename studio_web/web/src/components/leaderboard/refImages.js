export const GENRE_REF_MAP = {
  Portrait: 'reference.png',
  OutdoorPortrait: 'sessions/antigravity/m36_real_baseline/ref_OutdoorPortrait.png',
  CityStreet: 'sessions/antigravity/m36_real_baseline/ref_CityStreet.png',
  Bridge: 'references/open_oil/192127524_bemberg_foundation_albert_marquet_bridge.jpg',
  Water: 'references/open_oil/203931672_sorolla_museum_reflections_in_a_fountain.jpg',
  Forest: 'references/open_oil/192180288_bemberg_foundation_andr_derain_la_clairi.jpg',
  Harbor: 'references/open_oil/193300011_bemberg_foundation_henri_matisse_boats_i.jpg',
}

export function getRefImagePath(run) {
  if (!run) return null
  if (run.ref_path) return run.ref_path
  return GENRE_REF_MAP[run.genre] || null
}
