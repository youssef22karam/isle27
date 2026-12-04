// The water's two baked textures. Everything the water shaders look up that used to be simulated every frame
// (isle23: the ocean FFT's displacement / derivative / foam cascades, the caustics compute passes, the swamp
// algae's eleven noise octaves, the surf foam simulation) is worked out here ONCE, on the processor, when the
// page loads — about a quarter of a second — and never again. At run time the water only samples them.
//
//   wave texture (rgba8, 256², mipmapped, tileable)
//     r, g   the surface slope of a wind sea: 64 short-crested wave trains with whole numbers of cycles to the tile (so it
//            repeats without a seam), running downwind (+u) with a directional spread, their crests sharpened
//            the way a choppy sea's are (each point is pulled toward its crest: the horizontal displacement of
//            a trochoidal wave, resampled back onto the grid)
//     b      the height of that sea (for the light through wave crests)
//     a      where it breaks: the folding of that displacement (its Jacobian) — the whitecaps' seed
//   fx texture (rgba8, 256², mipmapped, tileable)
//     r      the caustic net: Dave Hoskins' tileable water caustic (MIT, Shadertoy MdlXz8), as isle23's
//            FreshLight drew it, frozen at one moment (two drifting copies of it, darkest of the two, dance)
//     g      where swamp algae gathers: smooth mats, combed into curves by a slow swirl
//     b      the mats' clumps and single fronds
//     a      foam lace: the cell walls of two sizes of bubbles, patchy
//
// The functions that fill the arrays touch no GPU, so a tool can run them in Node and write them out as images
// (tools/water-check.mjs).
import { Texture } from '../engine/gpu/Texture.js';
import { generateMipmaps } from '../engine/gpu/Mipmaps.js';
import { ShaderModule } from '../engine/gpu/Shader.js';
export const BAKE_N = 256;
export const SLOPE_MAX = 1.0; // slopes are stored as ( s / SLOPE_MAX ) * 0.5 + 0.5
export const SLOPE_RMS = 0.2; // the baked sea's root-mean-square slope before sharpening (a fresh breeze)
export const CAUSTIC_MAX = 0.6; // the net is stored as sqrt( c / CAUSTIC_MAX ): its dark end keeps its steps
const TAU = Math.PI * 2;
function mulberry32( a ) {
	return () => {
		a |= 0; a = a + 0x6D2B79F5 | 0;
		let t = Math.imul( a ^ a >>> 15, 1 | a );
		t = t + Math.imul( t ^ t >>> 7, 61 | t ) ^ t;
		return ( ( t ^ t >>> 14 ) >>> 0 ) / 4294967296;
	};
}
const clamp01 = ( x ) => ( x < 0 ? 0 : x > 1 ? 1 : x );
const sstep = ( a, b, x ) => { const t = clamp01( ( x - a ) / ( b - a ) ); return t * t * ( 3 - 2 * t ); };
// bilinear lookup of a wrapped N x N field at grid coordinates ( x, y )
function wrapSample( f, N, x, y ) {
	const x0 = Math.floor( x ), y0 = Math.floor( y ), tx = x - x0, ty = y - y0;
	const xa = ( ( x0 % N ) + N ) % N, ya = ( ( y0 % N ) + N ) % N, xb = ( xa + 1 ) % N, yb = ( ya + 1 ) % N;
	return ( f[ ya * N + xa ] * ( 1 - tx ) + f[ ya * N + xb ] * tx ) * ( 1 - ty ) + ( f[ yb * N + xa ] * ( 1 - tx ) + f[ yb * N + xb ] * tx ) * ty;
}
// ------------------------------------------------------------------------------------------------ the wave texture
// Returns { data: Uint8Array( N * N * 4 ), stats }.
export function bakeWaveField( N = BAKE_N, seed = 11 ) {
	const rnd = mulberry32( seed );
	const COUNT = 64, CHOP = 1.15;
	const h = new Float32Array( N * N ), dx = new Float32Array( N * N ), dy = new Float32Array( N * N );
	const cA = new Float32Array( N ), sA = new Float32Array( N ), cB = new Float32Array( N ), sB = new Float32Array( N );
	let slopeVar = 0;
	const trains = [];
	for ( let w = 0; w < COUNT; w ++ ) {
		// 3 .. 27 cycles to the tile (nothing so long that the tile's own repeat shows), more of them short;
		// round the wind in a short-crested sea's wide fan, the short ones wider still
		const kMag = 3 * Math.pow( 9, rnd() );
		const spread = 0.72 + 0.5 * Math.min( 1, kMag / 20 );
		const ang = ( rnd() + rnd() + rnd() - 1.5 ) * 1.3 * spread;
		let kx = Math.round( kMag * Math.cos( ang ) ), ky = Math.round( kMag * Math.sin( ang ) );
		if ( kx === 0 && ky === 0 ) kx = 2;
		const k = Math.hypot( kx, ky );
		// height in tile units; steepness falls off gently with wave number, as a wind sea's does
		const amp = ( 0.6 + 0.8 * rnd() ) / ( TAU * Math.pow( k, 1.55 ) );
		trains.push( { kx, ky, k, amp, ph: rnd() * TAU } );
		slopeVar += 0.5 * ( amp * TAU * k ) ** 2;
	}
	// scaled so that the sea has exactly the slope it is named for
	const norm = SLOPE_RMS / Math.sqrt( slopeVar );
	for ( const t of trains ) {
		const a = t.amp * norm;
		for ( let i = 0; i < N; i ++ ) {
			const A = TAU * t.kx * i / N + t.ph, B = TAU * t.ky * i / N;
			cA[ i ] = Math.cos( A ); sA[ i ] = Math.sin( A ); cB[ i ] = Math.cos( B ); sB[ i ] = Math.sin( B );
		}
		const ux = t.kx / t.k * a * CHOP, uy = t.ky / t.k * a * CHOP;
		for ( let j = 0; j < N; j ++ ) {
			const cb = cB[ j ], sb = sB[ j ], row = j * N;
			for ( let i = 0; i < N; i ++ ) {
				const c = cA[ i ] * cb - sA[ i ] * sb, s = sA[ i ] * cb + cA[ i ] * sb;
				h[ row + i ] += a * c;
				// a trochoid: the water moves toward the crest it rides
				dx[ row + i ] -= ux * s;
				dy[ row + i ] -= uy * s;
			}
		}
	}
	// the folding of the displacement ( 1 where the surface is stretched flat, toward 0 where a crest pinches )
	const jac = new Float32Array( N * N );
	const at = ( f, i, j ) => f[ ( ( j + N ) % N ) * N + ( ( i + N ) % N ) ];
	for ( let j = 0; j < N; j ++ ) for ( let i = 0; i < N; i ++ ) {
		const dxx = ( at( dx, i + 1, j ) - at( dx, i - 1, j ) ) * N * 0.5, dxy = ( at( dx, i, j + 1 ) - at( dx, i, j - 1 ) ) * N * 0.5;
		const dyx = ( at( dy, i + 1, j ) - at( dy, i - 1, j ) ) * N * 0.5, dyy = ( at( dy, i, j + 1 ) - at( dy, i, j - 1 ) ) * N * 0.5;
		jac[ j * N + i ] = ( 1 + dxx ) * ( 1 + dyy ) - dxy * dyx;
	}
	// back onto the grid: the point that lands at q set out from about q - D( q )
	const hc = new Float32Array( N * N ), jc = new Float32Array( N * N );
	for ( let j = 0; j < N; j ++ ) for ( let i = 0; i < N; i ++ ) {
		const q = j * N + i, sx = i - dx[ q ] * N, sy = j - dy[ q ] * N;
		hc[ q ] = wrapSample( h, N, sx, sy );
		jc[ q ] = wrapSample( jac, N, sx, sy );
	}
	let hMin = Infinity, hMax = - Infinity;
	for ( let q = 0; q < N * N; q ++ ) { if ( hc[ q ] < hMin ) hMin = hc[ q ]; if ( hc[ q ] > hMax ) hMax = hc[ q ]; }
	// the whitecaps' seed, between the median fold (0) and the sharpest half percent (1)
	const sorted = Float32Array.from( jc ).sort();
	const jMed = sorted[ sorted.length >> 1 ], jLow = sorted[ Math.floor( sorted.length * 0.005 ) ];
	const data = new Uint8Array( N * N * 4 );
	let clipped = 0, rms = 0, sMax = 0;
	for ( let j = 0; j < N; j ++ ) for ( let i = 0; i < N; i ++ ) {
		const q = j * N + i, o = q * 4;
		const sx = ( at( hc, i + 1, j ) - at( hc, i - 1, j ) ) * N * 0.5, sy = ( at( hc, i, j + 1 ) - at( hc, i, j - 1 ) ) * N * 0.5;
		rms += sx * sx + sy * sy;
		sMax = Math.max( sMax, Math.abs( sx ), Math.abs( sy ) );
		if ( Math.abs( sx ) > SLOPE_MAX || Math.abs( sy ) > SLOPE_MAX ) clipped ++;
		data[ o ] = Math.round( clamp01( sx / SLOPE_MAX * 0.5 + 0.5 ) * 255 );
		data[ o + 1 ] = Math.round( clamp01( sy / SLOPE_MAX * 0.5 + 0.5 ) * 255 );
		data[ o + 2 ] = Math.round( clamp01( ( hc[ q ] - hMin ) / ( hMax - hMin ) ) * 255 );
		data[ o + 3 ] = Math.round( clamp01( ( jMed - jc[ q ] ) / ( jMed - jLow ) ) * 255 );
	}
	return { data, stats: { slopeRms: Math.sqrt( rms / ( N * N ) ), slopeMax: sMax, clipped: clipped / ( N * N ), heightRange: hMax - hMin } };
}
// ------------------------------------------------------------------------------------------------ the fx texture
// Dave Hoskins' tileable water caustic, as isle23's freshwater/FreshLight.js threadsAt(): one tile to a unit of uv.
export function causticThreads( u, v, t ) {
	const px = ( u - Math.floor( u ) ) * TAU - 250, py = ( v - Math.floor( v ) ) * TAU - 250;
	let ix = px, iy = py, c = 1;
	for ( let n = 0; n < 3; n ++ ) {
		const tt = t * ( 1 - 3.5 / ( n + 1 ) );
		const nx = px + Math.cos( tt - ix ) + Math.sin( tt + iy ), ny = py + Math.sin( tt - iy ) + Math.cos( tt + ix );
		ix = nx; iy = ny;
		const sn = Math.sin( ix + tt ), cs = Math.cos( iy + tt );
		c += Math.abs( sn * cs ) / ( 0.005 * Math.sqrt( px * px * cs * cs + py * py * sn * sn + 1e-8 ) );
	}
	c = 1.15 - Math.pow( c / 3, 1.35 );
	return Math.pow( Math.abs( c ), 7 );
}
// value noise on a lattice that wraps every `per` cells: whole-number hashing, quintic fade
function latticeHash( x, y, per, seed ) {
	const wx = ( ( x % per ) + per ) % per, wy = ( ( y % per ) + per ) % per;
	let hsh = Math.imul( wx, 0x9E3779B1 ) + Math.imul( wy, 0x85EBCA6B ) + Math.imul( per + seed * 131, 0xC2B2AE35 ) | 0;
	hsh ^= hsh >>> 15; hsh = Math.imul( hsh, 0x2C1B3C6D );
	hsh ^= hsh >>> 12; hsh = Math.imul( hsh, 0x297A2D39 );
	hsh ^= hsh >>> 15;
	return ( hsh >>> 8 ) / 16777216;
}
// u, v in tile units (0 .. 1 is one tile)
function tileNoise( u, v, per, seed = 0 ) {
	const x = u * per, y = v * per, xi = Math.floor( x ), yi = Math.floor( y ), fx = x - xi, fy = y - yi;
	const ux = fx * fx * fx * ( fx * ( fx * 6 - 15 ) + 10 ), uy = fy * fy * fy * ( fy * ( fy * 6 - 15 ) + 10 );
	const a = latticeHash( xi, yi, per, seed ), b = latticeHash( xi + 1, yi, per, seed ), c = latticeHash( xi, yi + 1, per, seed ), d = latticeHash( xi + 1, yi + 1, per, seed );
	return ( a + ( b - a ) * ux ) * ( 1 - uy ) + ( c + ( d - c ) * ux ) * uy;
}
// distance between the nearest two feature points of a wrapped grid of `cells` cells: 0 on a cell wall
function tileCellWall( u, v, cells, seed ) {
	const x = u * cells, y = v * cells, xi = Math.floor( x ), yi = Math.floor( y );
	let d1 = 1e9, d2 = 1e9;
	for ( let j = - 1; j <= 1; j ++ ) for ( let i = - 1; i <= 1; i ++ ) {
		const cx = xi + i, cy = yi + j;
		const ox = cx + 0.5 + ( latticeHash( cx, cy, cells, seed ) - 0.5 ) * 0.9 - x, oy = cy + 0.5 + ( latticeHash( cx, cy, cells, seed + 7 ) - 0.5 ) * 0.9 - y;
		const d = ox * ox + oy * oy;
		if ( d < d1 ) { d2 = d1; d1 = d; } else if ( d < d2 ) d2 = d;
	}
	return Math.sqrt( d2 ) - Math.sqrt( d1 );
}
// Returns { data: Uint8Array( N * N * 4 ), stats: { causticMean } } — causticMean is the mean of the darker of two
// independent looks at the net, which is how the shaders read it (WaterLight.js): the light it takes from between
// the threads is given back along them, so a bed is as bright on the whole as it was.
export function bakeFxField( N = BAKE_N, seed = 5 ) {
	const data = new Uint8Array( N * N * 4 );
	const caust = new Float32Array( N * N );
	for ( let j = 0; j < N; j ++ ) for ( let i = 0; i < N; i ++ ) {
		const u = ( i + 0.5 ) / N, v = ( j + 0.5 ) / N, q = j * N + i, o = q * 4;
		// r: the caustic net
		const c = Math.min( causticThreads( u, v, 23 ), CAUSTIC_MAX );
		const enc = Math.round( Math.sqrt( c / CAUSTIC_MAX ) * 255 );
		data[ o ] = enc;
		caust[ q ] = ( enc / 255 ) ** 2 * CAUSTIC_MAX; // as the shader will decode it
		// g: algae mats (the tile is 64 m: masses of 16 m, 4 m and 1 m), read through a slow swirl
		const su = u + ( tileNoise( u, v, 2, seed + 1 ) - 0.5 ) * 0.2, sv = v + ( tileNoise( u, v, 2, seed + 2 ) - 0.5 ) * 0.2;
		const mats = tileNoise( su, sv, 4, seed + 3 ) * 0.56 + tileNoise( su, sv, 16, seed + 4 ) * 0.28 + tileNoise( su, sv, 64, seed + 5 ) * 0.16;
		data[ o + 1 ] = Math.round( clamp01( mats ) * 255 );
		// b: clumps and fronds (the tile is 8 m: grains of 25 cm, specks of 6 cm)
		data[ o + 2 ] = Math.round( clamp01( tileNoise( u, v, 32, seed + 6 ) * 0.55 + tileNoise( u, v, 128, seed + 7 ) * 0.45 ) * 255 );
		// a: foam lace (the tile is 12.8 m: bubbles of 90 cm and 35 cm), in patches
		const big = 1 - sstep( 0.0, 0.42, tileCellWall( u, v, 14, seed + 8 ) );
		const small = 1 - sstep( 0.0, 0.5, tileCellWall( u, v, 37, seed + 9 ) );
		const patch = tileNoise( u, v, 6, seed + 10 ) * 0.6 + tileNoise( u, v, 19, seed + 11 ) * 0.4;
		data[ o + 3 ] = Math.round( clamp01( ( big * 0.62 + small * 0.48 ) * ( 0.45 + 0.75 * patch ) ) * 255 );
	}
	// the mean of the darker of two independent looks
	const rnd = mulberry32( seed * 977 + 1 );
	let sum = 0, mean1 = 0;
	const PAIRS = 60000;
	for ( let k = 0; k < PAIRS; k ++ ) {
		const a = caust[ Math.floor( rnd() * N * N ) ], b = caust[ Math.floor( rnd() * N * N ) ];
		sum += Math.min( a, b );
		mean1 += a;
	}
	return { data, stats: { causticMean: sum / PAIRS, causticMeanSingle: mean1 / PAIRS } };
}
// ------------------------------------------------------------------------------------------------ on the GPU
let _baked = null;
// { wave, fx: Texture, stats: { wave, fx }, ms } — baked on first use, then shared by every water shader
export function getWaterTextures() {
	if ( _baked ) return _baked;
	const t0 = performance.now();
	const wave = bakeWaveField(), fx = bakeFxField();
	const make = ( label, data ) => {
		const tex = new Texture( { label, width: BAKE_N, height: BAKE_N, format: 'rgba8unorm', mips: true, usage: [ 'sample', 'copyDst' ], data } );
		tex.getGPU();
		generateMipmaps( tex );
		return tex;
	};
	_baked = { wave: make( 'waterWaves', wave.data ), fx: make( 'waterFx', fx.data ), stats: { wave: wave.stats, fx: fx.stats }, ms: performance.now() - t0 };
	return _baked;
}
// The fx texture's binding, as a module: the sheets and the lighting hooks both read it, and a shader that has both
// (the sheets') must declare it once.
let _fxModule = null;
export function waterFxModule() {
	if ( ! _fxModule ) _fxModule = new ShaderModule( { name: 'waterFx', bindings: { waterFxTex: { texture: getWaterTextures().fx } }, code: '// (waterFxTex: the baked caustic net, algae mats, clumps and foam lace)\n' } );
	return _fxModule;
}
