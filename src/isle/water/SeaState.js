// The state of the sea, as numbers. No GPU here: everything in this file runs in Node (tools/water-check.mjs).
//
// Two seas are blended into one surface, each copied from the project that had it right:
//
//   the open sea   sea1 (github.com/youssef22karam/sea1): a JONSWAP wind sea and a swell, driven by ONE storm
//                  value (0 .. 1) and ONE wave-height factor (0.2 .. 2.5). Its heights are kept exactly — the
//                  significant wave height is sea1's own estimate, Hs = 4 sqrt( m0 wind sea + m0 swell ): 3.5 m
//                  on a clear day, 8.5 m in a full storm — but the surface is NOT an FFT. The same spectrum is
//                  cut into SEA_WAVES fixed frequency bands and each band becomes one Gerstner (trochoidal) wave
//                  train; together the trains of a system carry exactly that system's energy. Frequencies and headings never change, only
//                  amplitudes do: a storm rising moves energy into the long trains, nothing slides or re-rolls.
//   the surf       water / Tidewater (github.com/youssef22karam/water, ocean/ShoreWaves.js): waves that follow
//                  the baked travel-time field up the beach, in sets, shoal by Green's law, break where
//                  H > gamma * depth, run on as bores and climb the sand as swash. Its heights are kept exactly
//                  too: offshore amplitude 0.34 m (Breezy), 0.56 m (Choppy), 0.90 m (Storm), periods 9 / 8.5 / 12 s.
//
// The two meet by depth: each Gerstner train dies out over the depth it starts to feel the bottom at (long trains
// first, see shoalDepth), the surf fades in between 26 m and 13 m of water — and a limiter keeps the sum of all
// troughs above the bed whatever the sliders say, so the sea bed is never uncovered.
export const GRAV = 9.81;
const TAU = Math.PI * 2;
export const clamp = ( x, a, b ) => Math.min( b, Math.max( a, x ) );
export const lerp = ( a, b, t ) => a + ( b - a ) * t;
export const sstep = ( a, b, x ) => { const t = clamp( ( x - a ) / ( b - a ), 0, 1 ); return t * t * ( 3 - 2 * t ); };
const fract = ( x ) => x - Math.floor( x );
// ------------------------------------------------------------------------------------------------ sea1
// sea1's two wave systems (fetch in km): what they are at 0 % storm and what a 100 % storm drives them to
// (its REF table), its choppiness, and its wave-height factor's range.
export const SEA1 = {
	calm: { ws: { scale: 1, wind: 11, fetch: 120 }, sw: { scale: 0.7, wind: 6, fetch: 600 }, chop: 0.9 },
	storm: { ws: { scale: 1, wind: 19, fetch: 300 }, sw: { scale: 0.7, wind: 12, fetch: 900 }, chop: 2 },
	peak: 3.3, // JONSWAP peak enhancement
	heightMin: 0.2, heightMax: 2.5,
	stormEase: 5, heightEase: 0.8, // s: how fast the sea follows the two bars (sea1's own easing)
};
export function sea1Systems( storm ) {
	const s = clamp( storm, 0, 1 ), A = SEA1.calm, B = SEA1.storm;
	const sys = ( a, b ) => ( { scale: lerp( a.scale, b.scale, s ), wind: lerp( a.wind, b.wind, s ), fetch: lerp( a.fetch, b.fetch, s ) } );
	return { ws: sys( A.ws, B.ws ), sw: sys( A.sw, B.sw ), chop: lerp( A.chop, B.chop, s ) };
}
// sea1's variance estimate of one system (m0, m²) at wave-height factor h — verbatim
export function hsVar( S, h ) {
	const u = Math.max( S.wind, 0.1 ), F = S.fetch * 1e3, w = 22 * Math.pow( u * F / 96.2, - 0.33 );
	return 1.3 * S.scale * h * h * 0.076 * Math.pow( 9.81 * F / ( u * u ), - 0.22 ) * 96.2 / ( 5 * w ** 4 );
}
// significant wave height of the open sea (m): sea1's read-out
export function seaHs( storm, h ) {
	const s = sea1Systems( storm );
	return 4 * Math.sqrt( hsVar( s.ws, h ) + hsVar( s.sw, h ) );
}
// sea1: big seas get less choppiness, so crests never fold over
export const chopFor = ( chop, hs ) => chop / ( 1 + 0.08 * Math.max( hs - 3, 0 ) );
// JONSWAP, as sea1's spectrum.ts (deep water, unit scale)
function jonswap( omega, S ) {
	const F = S.fetch * 1e3, u = Math.max( S.wind, 0.1 );
	const alpha = 0.076 * Math.pow( GRAV * F / ( u * u ), - 0.22 ), wp = 22 * Math.pow( u * F / ( GRAV * GRAV ), - 0.33 );
	const sigma = omega <= wp ? 0.07 : 0.09, d = omega - wp;
	const r = Math.exp( - ( d * d ) / ( 2 * sigma * sigma * wp * wp ) );
	return alpha * GRAV * GRAV * Math.pow( omega, - 5 ) * Math.exp( - 1.25 * Math.pow( wp / omega, 4 ) ) * Math.pow( SEA1.peak, r );
}
// ---- the Gerstner trains: fixed frequencies (rad/s, log-spaced), fixed headings off their system's own
const bandOf = ( lo, hi, n ) => Array.from( { length: n }, ( _, i ) => lo * Math.pow( hi / lo, i / ( n - 1 ) ) );
const SWELL_W = bandOf( 0.40, 1.05, 6 ); // 385 m .. 56 m long
// (The trains end at ~13 m. In a spectrum's tail every band has the same SLOPE, so one train per band draws
// the short chop as a perfectly regular weave; that scale is the baked wind-sea texture's, which is irregular.
// Closer frequencies also beat against each other: the sea comes in groups instead of a lattice.)
const WIND_W = bandOf( 0.50, 2.20, 16 ); // 247 m .. 12.7 m long
const WIND_TAPER = [ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.85, 0.65, 0.45, 0.28, 0.15 ]; // share of its band's energy a train keeps
const SWELL_SPREAD = [ - 0.10, 0.07, - 0.04, 0.12, - 0.15, 0.18 ];
// the trains that carry most of a wind sea's energy run close to the wind; the short ones fan out
const WIND_SPREAD = [ 0.30, - 0.22, 0.12, - 0.38, 0.26, - 0.10, 0.42, - 0.30, 0.55, - 0.62, 0.38, - 0.80, 0.90, - 0.55, 0.70, - 0.95 ].map( ( s, i ) => s * lerp( 0.6, 1.1, i / 15 ) );
function trains( W, spread, sys, seed, taper = null ) {
	const r = W[ 1 ] / W[ 0 ], e = Math.sqrt( r );
	return W.map( ( omega, i ) => {
		const k = omega * omega / GRAV, length = TAU / k;
		return {
			sys, omega, k, length, angle: spread[ i ], lo: omega / e, hi: omega * e, taper: taper ? taper[ i ] : 1,
			phase0: fract( ( i + 1 ) * 0.6180339887 + seed ) * TAU,
			// the depth this train has all of its height from; it dies out toward the beach below it
			shoalDepth: clamp( length * 0.22, 1.2, 36 ),
		};
	} );
}
// sys 0: the swell (runs with the ocean swell that also feeds the surf); sys 1: the wind sea (runs downwind)
export const SEA_WAVES = [ ...trains( SWELL_W, SWELL_SPREAD, 0, 0.17 ), ...trains( WIND_W, WIND_SPREAD, 1, 0.61, WIND_TAPER ) ];
export const SEA_N = SEA_WAVES.length;
// energy of one system inside each of its trains' bands (8-point midpoint rule in log frequency)
function bandEnergy( S, wave ) {
	let e = 0;
	const n = 8, l0 = Math.log( wave.lo ), l1 = Math.log( wave.hi ), dl = ( l1 - l0 ) / n;
	for ( let i = 0; i < n; i ++ ) { const w = Math.exp( l0 + ( i + 0.5 ) * dl ); e += jonswap( w, S ) * w * dl; }
	return e * wave.taper;
}
// Amplitudes (m) of the SEA_N trains for a storm value and a height factor. Each system's trains share out
// exactly sea1's variance for that system, so 4 sqrt( sum a² / 2 ) IS seaHs( storm, h ).
export function seaAmplitudes( storm, h, out = new Float64Array( SEA_N ) ) {
	const sys = sea1Systems( storm ), S = [ sys.sw, sys.ws ], total = [ 0, 0 ];
	for ( let i = 0; i < SEA_N; i ++ ) { const w = SEA_WAVES[ i ]; out[ i ] = bandEnergy( S[ w.sys ], w ); total[ w.sys ] += out[ i ]; }
	const target = [ hsVar( sys.sw, h ), hsVar( sys.ws, h ) ];
	for ( let i = 0; i < SEA_N; i ++ ) { const q = SEA_WAVES[ i ].sys; out[ i ] = Math.sqrt( 2 * out[ i ] * target[ q ] / Math.max( total[ q ], 1e-12 ) ); }
	return out;
}
// Horizontal (choppy) displacement factor: sea1's eased choppiness, kept clear of fold-over for THIS set of trains
export function seaChop( chop, hs, amps ) {
	let ss = 0;
	for ( let i = 0; i < SEA_N; i ++ ) { const s = amps[ i ] * SEA_WAVES[ i ].k; ss += s * s; }
	const sigma = Math.sqrt( ss / 2 );
	return Math.min( chopFor( chop, hs ), 0.85 / ( 2.6 * sigma + 1e-3 ) );
}
// how much of the open sea's height is left over water this deep: per train, and the limiter that keeps the
// deepest possible trough above the bed (the shaders' seaDisplace / seaSurface, term for term)
export const SEA_TROUGH_SHARE = 0.42; // of the depth, at most, may be taken by all the troughs together
// ------------------------------------------------------------------------------------------------ the surf
// Tidewater's surf (ShoreWaves.js uniforms + its Conditions presets). Storm 0 / 0.5 / 1 are its Breezy / Choppy
// / Storm; the wave-height factor scales the amplitude, to its own slider's top (1.4 m, a 2.8 m wave offshore).
export const SHORE = {
	amp: [ 0.34, 0.56, 0.9 ], period: [ 9, 8.5, 12 ], wind: [ 7, 12, 20 ], whitecaps: [ 0.5, 0.75, 1 ],
	ampMax: 1.4, variation: 0.55, gamma: 0.78, breakSpan: 0.13, curl: 1, runup: 1,
	beachSlope: 0.066, swashUp: 0.4, swashDown: 0.55, deep: 26, wrap: 448, dryTime: 28,
};
export const stormCurve = ( a, s ) => ( s < 0.5 ? lerp( a[ 0 ], a[ 1 ], clamp( s, 0, 1 ) * 2 ) : lerp( a[ 1 ], a[ 2 ], clamp( s, 0, 1 ) * 2 - 1 ) );
export const shoreAmplitude = ( storm, h ) => Math.min( SHORE.ampMax, stormCurve( SHORE.amp, storm ) * h );
// the tallest a wave of this offshore amplitude stands when it breaks (crest to trough, m), for the read-out
export function breakerHeight( amp, gamma = SHORE.gamma ) {
	const db = Math.pow( amp * 3.556 / gamma, 0.8 );
	return amp * Math.pow( 10 / clamp( db, 0.35, 10 ), 0.25 ) * 2 * 1.22;
}
// the highest the swash can climb above the still water line (m) — bounds the beach the sheet has to cover
export const swashTop = ( amp, runup = 1 ) => amp * 2.1 * 2.1 * 1.07 * runup + 0.35;
// the lowest a trough can pull the water down at the beach (m below still water)
export const swashLow = ( amp ) => 0.5 + amp * 1.35;
// per-wave random number: exact in 32 and 64 bits alike (see WaveWGSL.js shoreHash1)
const hash1 = ( x ) => fract( x * 0.6180339887 + 0.371 );
function shoreBar( along ) {
	const w = Math.sin( along * 0.021 + 1.9 ) * 1.4 + Math.sin( along * 0.009 + 0.3 ) * 0.9;
	const r = Math.sin( along * 0.059 + w );
	const width = 0.8 + Math.sin( along * 0.017 + 4.1 ) * 0.08;
	const rip = sstep( width, 0.985, r );
	const bar = 0.9 + ( Math.sin( along * 0.031 + 7.3 ) * 0.6 + Math.sin( along * 0.083 + 1.1 ) * 0.4 ) * 0.14;
	return { k: bar * ( 1 - rip * 0.58 ), rip };
}
export function shoreWobble( along ) {
	return Math.sin( along * 0.029 + 0.7 ) * 0.07 + Math.sin( along * 0.083 + 2.1 ) * 0.035
		+ Math.sin( along * 0.19 + 0.4 ) * 0.022 + Math.sin( along * 0.37 + 2.6 ) * 0.011 + shoreBar( along ).rip * 0.045;
}
// height of wave number m at a place along the beach (ShoreWaves.shoreWaveAmp; m wrapped so the clock can be)
export function shoreWaveAmp( m0, along, S ) {
	const m = m0 - SHORE.wrap * Math.floor( m0 / SHORE.wrap );
	const waveSet = Math.abs( Math.sin( m * Math.PI / 7 ) ) * 0.6 + 0.55;
	const rnd = ( hash1( m ) - 0.5 ) * 2;
	const warp = Math.sin( along * 0.016 + m * 0.9 ) * 1.6;
	const a1 = Math.sin( along * 0.062 + m * 1.7 + warp );
	const a2 = Math.sin( along * 0.13 + m * 4.1 + 1.3 - warp * 0.7 );
	const a3 = Math.sin( along * 0.29 + m * 2.3 + warp * 0.5 ) * 0.6 + Math.sin( along * 0.47 + m * 5.9 + 0.8 ) * 0.4;
	const alongV = a1 * 0.6 + a2 * 0.4 + a3 * 0.28;
	return Math.max( S.amplitude * waveSet * ( 1 + rnd * S.variation * 0.5 + alongV * S.variation * 0.7 ) * shoreBar( along ).k, 0.02 );
}
// ShoreWaves.shoreBreakParams
export function shoreBreak( A, d, S, P = {} ) {
	P.db = Math.pow( A * 3.556 / S.gamma, 0.8 );
	P.b = ( P.db - d ) / ( P.db * S.breakSpan );
	P.Ash = A * Math.pow( 10 / clamp( d, 0.35, 10 ), 0.25 );
	P.p = lerp( 1, 3, sstep( - 2.5, 0, P.b ) );
	P.meanP = 1 / Math.sqrt( ( P.p + 0.25 ) * Math.PI );
	P.crestPeak = 1 + sstep( - 1, 0.3, P.b ) * 0.22;
	P.yc = P.Ash * 2 * ( 1 - P.meanP ) * P.crestPeak;
	P.yt = P.Ash * - 2 * P.meanP * P.crestPeak;
	P.H = P.yc - P.yt;
	P.wBore = sstep( 0.85, 1.35, P.b );
	P.Xi = P.H * 0.8;
	P.Hb = Math.min( P.H * 0.6, Math.max( d, 0 ) * 0.75 ) * ( sstep( 0, 0.3, d ) * 0.7 + 0.3 );
	P.ycB = lerp( P.yc, P.yt * 0.6 + P.Hb, P.wBore );
	P.ytB = lerp( P.yt, P.yt * 0.6, P.wBore );
	P.Xc = lerp( 0, P.Xi - P.Hb * 0.55, P.wBore ) * sstep( 0.03, 0.3, P.Hb );
	P.Wt = lerp( P.H * lerp( 0.25, 0.55, sstep( 0.1, 0.9, P.b ) ), P.Hb * 0.6 + 0.08, P.wBore );
	return P;
}
// ShoreWaves.shoreProfile: the cross-section at phase u (crest at 0, u < 0 shoreward): out.x shoreward
// displacement, out.y height above the mean
export function shoreProfile( u, lam, P, curl, out = {} ) {
	const skew = sstep( - 3, 0, P.b ) * 0.55;
	const phi = u - skew * ( 1 - Math.cos( u * TAU ) ) / TAU;
	const c = Math.max( ( Math.cos( phi * TAU ) + 1 ) * 0.5, 0 );
	const yPre = P.Ash * 2 * ( Math.pow( c, P.p ) - P.meanP ) * P.crestPeak;
	const xPre = Math.sin( u * TAU ) * P.Ash * ( sstep( - 3, 0, P.b ) * 0.25 + 0.1 );
	const uf = 0.09, inFace = u > - uf, th = clamp( - u / uf, 0, 1 ) * Math.PI / 2;
	const fx = lerp( 1 - Math.cos( th ), Math.sin( th ), P.wBore ), fy = lerp( 1 - Math.sin( th ), Math.cos( th ), P.wBore );
	const sTr = clamp( ( - u - uf ) / ( 0.5 - uf ), 0, 1 );
	const xFront = ( inFace ? P.Xc + P.Wt * fx : lerp( P.Xc + P.Wt, lam * 0.5, sTr ) ) + u * lam;
	const yFront = inFace ? P.ytB + ( P.ycB - P.ytB ) * fy : P.ytB;
	const cb = Math.pow( Math.max( ( Math.cos( u * TAU * 0.85 ) + 1 ) * 0.5, 0 ), P.p );
	const yBack = P.ytB + ( P.ycB - P.ytB ) * lerp( cb, Math.exp( u * - 7 ), P.wBore );
	const xBack = P.Xc * Math.exp( u * - 6 ) * ( 1 - sstep( 0.35, 0.5, u ) ) + xPre * ( 1 - P.wBore );
	const wC = sstep( - 0.35, 0.25, P.b ) * curl;
	out.x = lerp( xPre, u < 0 ? xFront : xBack, wC );
	out.y = lerp( yPre, u < 0 ? yFront : yBack, wC );
	return out;
}
// ------------------------------------------------------------------------------------------------ the shore field
// computeShoreField() marks water the swell cannot reach, and land more than a few cells from the sea, with an
// arrival time of 1e5 s. Read bilinearly, one such texel next to a real one sweeps the phase through thousands
// of periods inside a single cell: a comb of waves out of nowhere. Here the real arrival times are carried a few
// cells into the unreached ones (their exposure stays 0, so nothing is drawn there — the phase is just sane).
export const SHORE_INVALID = 5e4;
export function prepareShoreField( field, passes = 6 ) {
	const { data, res } = field, N = res * res;
	let tMin = Infinity, tMax = - Infinity;
	for ( let k = 0; k < N; k ++ ) { const t = data[ k * 4 ]; if ( t < SHORE_INVALID ) { if ( t < tMin ) tMin = t; if ( t > tMax ) tMax = t; } }
	for ( const ch of [ 0, 3 ] ) {
		let prev = new Float32Array( N );
		for ( let pass = 0; pass < passes; pass ++ ) {
			for ( let k = 0; k < N; k ++ ) prev[ k ] = data[ k * 4 + ch ];
			let changed = false;
			for ( let j = 0; j < res; j ++ ) for ( let i = 0; i < res; i ++ ) {
				const k = j * res + i;
				if ( prev[ k ] < SHORE_INVALID ) continue;
				let s = 0, n = 0;
				if ( i > 0 && prev[ k - 1 ] < SHORE_INVALID ) { s += prev[ k - 1 ]; n ++; }
				if ( i < res - 1 && prev[ k + 1 ] < SHORE_INVALID ) { s += prev[ k + 1 ]; n ++; }
				if ( j > 0 && prev[ k - res ] < SHORE_INVALID ) { s += prev[ k - res ]; n ++; }
				if ( j < res - 1 && prev[ k + res ] < SHORE_INVALID ) { s += prev[ k + res ]; n ++; }
				if ( n ) { data[ k * 4 + ch ] = s / n; changed = true; }
			}
			if ( ! changed ) break;
		}
	}
	field.tMin = Number.isFinite( tMin ) ? tMin : 0;
	field.tMax = Number.isFinite( tMax ) ? tMax : 0;
	field.prepared = true;
	return field;
}
// the field at a local place, bilinear — the shaders' terrainShoreSample() on the processor
export function sampleShoreField( field, x, z, out = {} ) {
	const { data, res, origin, size } = field;
	const fx = clamp( ( x - origin ) / size * res - 0.5, 0, res - 1.001 ), fz = clamp( ( z - origin ) / size * res - 0.5, 0, res - 1.001 );
	const i = Math.floor( fx ), j = Math.floor( fz ), tx = fx - i, tz = fz - j;
	const a = ( j * res + i ) * 4, b = a + 4, c = a + res * 4, d = c + 4;
	const at = ( o ) => ( data[ a + o ] * ( 1 - tx ) + data[ b + o ] * tx ) * ( 1 - tz ) + ( data[ c + o ] * ( 1 - tx ) + data[ d + o ] * tx ) * tz;
	out.T = at( 0 );
	out.dx = at( 1 );
	out.dz = at( 2 );
	out.Ts = at( 3 );
	out.exposure = Math.hypot( out.dx, out.dz );
	out.valid = out.T < SHORE_INVALID;
	return out;
}
