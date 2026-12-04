// Water: the surfaces, and the state of the water round the eye. Two draw calls, no pass and no target of its own.
//
//   the sea      ONE flat sheet at sea level that follows the camera (a fan of rings round the eye, fine near it
//                and coarse far away). One draw call.
//   fresh water  every lake, river and marsh as its own flat sheet at ITS OWN water level — the level field of
//                the hydrology data (data.fLevel) — all of them merged into ONE mesh. One more draw call for
//                however many bodies there are; rebuilt when the terrain window moves.
//   the waves    nothing is simulated. Each frame a few numbers are written into one small uniform block: the
//                phases and amplitudes of the open sea's Gerstner trains (sea1's storm sea, SeaState.js), the
//                clock of Tidewater's shore waves, and where the three layers of the baked wind sea
//                (WaterBake.js) have slid to — by the storm and wave-height bars, the wind and the sea-state
//                controls. They are worked out here in double precision and wrapped, so the surface neither
//                jumps when the floating origin moves nor loses its sharpness far from the world's origin; a
//                change of wind direction turns the trains about the eye, a change of surf period or a refilled
//                shore field is taken up about the eye's own shore, so the water near it never skips.
//   surfaceAt()  the processor's copy of the surface the vertex shader draws — the trains (solved back to the
//                parcel that stands at the asked place), their dying out toward the beach, the shore wave on
//                the travel-time field: height and slope of the water at a place. The swimmer and the boat
//                ride it (WaterQuery.js) and the eye is judged by it.
//   the eye      each frame: whose water is over the camera (the bodies' own type weights, the very ones the
//                shaders read), where its surface is, and whether the eye is under it. That drives the frame's
//                cameraUnderwater switch and the murk every shader fades into: its colour (blue-green in the
//                sea, greener to browner in fresh water, darker with depth), what it takes from each colour
//                channel on the way, and how it glows toward the sun.
//
// The murk's distances are not chosen here: they are bound to the kelp generation radius (marine/SeakelpMath.js).
import { Mesh } from '../engine/scene/Mesh.js';
import { BufferGeometry, Float32BufferAttribute } from '../engine/geometry/index.js';
import { LAYERS } from '../engine/render/SceneRenderer.js';
import { FrameUniforms, G } from '../engine/render/Frame.js';
import { inlandWeights } from '../islands/InlandWater.js';
import { KELP_TIERS, MURK_START, MURK_END } from '../marine/SeakelpMath.js';
import {
	createWaterShared, createSheetMaterial, SWELL_TRAINS, SWELL_SPEED, SEA_LAYERS, FRESH_LAYERS, STILL, SHOAL_MIN, SHOAL_FROM, SHOAL_DEEP, BEACH_LIFT,
} from './SheetMaterial.js';
import {
	SEA1, SEA_WAVES, SEA_N, SEA_TROUGH_SHARE, SHORE, GRAV, seaAmplitudes, seaHs, seaChop, swashTop, breakerHeight,
	shoreWaveAmp, shoreWobble, shoreBreak, shoreProfile, prepareShoreField, sampleShoreField,
} from './SeaState.js';
// ---- the sea sheet's mesh: a fan of rings round the eye. Out to SEA_MESH_NEAR each ring is `growth` wider
// than the last with `spokes` vertices round it (by Quality tier: SheetMaterial's WATER_TIERS) — vertices a few
// per cent of their distance apart, fine enough to carry the waves; beyond it the sheet only has to reach the horizon
const SEA_FIRST_RING = 0.6; // m
const SEA_MESH_NEAR = 1600; // m
const SEA_GROWTH_FAR = 1.22;
const ORIGIN_WRAP = 32768; // m: the floating origin as the surf's along-shore functions see it (kept small for 32-bit floats)
const wrapS = ( v ) => v - ORIGIN_WRAP * Math.round( v / ORIGIN_WRAP );
const wrapPi = ( a ) => a - TAU * Math.round( a / TAU );
// ---- the fresh sheets' mesh
const CELL = 4; // window texels per sheet cell (8 m cells at the window's 2 m texel)
const MARGIN = 2; // cells a body's sheet reaches past its own cells: covers the smoothed weights' edge
const SAME_LEVEL = 0.05; // m: cells within this of each other's level are one body's flat sheet
const SHEET_ORDER = - 20; // both sheets draw before the other late things (air motes, glass)
// ---- the murk each water fades into (scene units at full day, just under the surface)
const MURK = {
	sea: [ 0.030, 0.150, 0.175 ],
	lake: [ 0.055, 0.150, 0.090 ],
	river: [ 0.090, 0.140, 0.068 ],
	swamp: [ 0.125, 0.105, 0.045 ],
};
// ---- what a metre of each water takes from the colours of what is seen through it, before the murk closes in
// (red goes first in the sea, blue in the stained fresh waters): the cast of things a few metres off
const MURK_ABS = {
	sea: [ 0.085, 0.016, 0.006 ],
	lake: [ 0.070, 0.018, 0.030 ],
	river: [ 0.060, 0.036, 0.075 ],
	swamp: [ 0.080, 0.062, 0.125 ],
};
// how strongly each water glows toward the sun (the forward lobe of its scattering)
const MURK_GLOW = { sea: 0.85, lake: 0.7, river: 0.45, swamp: 0.3 };
const TAU = Math.PI * 2;
const fract = ( x ) => x - Math.floor( x );
const clamp = ( x, a, b ) => Math.min( b, Math.max( a, x ) );
const sstep = ( a, b, x ) => { const t = clamp( ( x - a ) / ( b - a ), 0, 1 ); return t * t * ( 3 - 2 * t ); };
// kn body codes that are inland water: 2 lake, 3 river, 4 tributary channel, 5 swamp, 6 estuary
const isFresh = ( b ) => b >= 2 && b <= 6;
// One flat fan of rings round the origin, out to `reach` metres. 1 + rings * spokes vertices.
function buildSeaGeometry( reach, spokes, growth ) {
	const radii = [];
	for ( let r = SEA_FIRST_RING; r < reach; r *= r < SEA_MESH_NEAR ? growth : SEA_GROWTH_FAR ) radii.push( r );
	radii.push( reach );
	const S = spokes;
	const pos = new Float32Array( ( 1 + radii.length * S ) * 3 );
	for ( let k = 0; k < radii.length; k ++ ) for ( let s = 0; s < S; s ++ ) {
		const a = s / S * Math.PI * 2, o = ( 1 + k * S + s ) * 3;
		pos[ o ] = Math.cos( a ) * radii[ k ];
		pos[ o + 2 ] = Math.sin( a ) * radii[ k ];
	}
	const idx = [];
	for ( let s = 0; s < S; s ++ ) idx.push( 0, 1 + ( s + 1 ) % S, 1 + s );
	for ( let k = 0; k + 1 < radii.length; k ++ ) for ( let s = 0; s < S; s ++ ) {
		const a = 1 + k * S + s, b = 1 + k * S + ( s + 1 ) % S, c = a + S, d = b + S;
		idx.push( a, b, c, b, d, c );
	}
	const geo = new BufferGeometry();
	geo.setAttribute( 'position', new Float32BufferAttribute( pos, 3 ) );
	geo.setIndex( idx );
	geo.computeBoundingSphere();
	return geo;
}
// Every lake, river and marsh of the terrain window as a flat sheet at its own level, merged into one geometry.
// A body is a run of connected cells of one kind (lake / river / marsh) at one level; its level is the mean of
// the hydrology level field over its texels. Each cell belongs to exactly one body, so no two sheets overlap.
function buildFreshGeometry( data ) {
	const res = data.res, n = Math.floor( res / CELL ), body = data.fBody, level = data.fLevel;
	const count = new Uint16Array( n * n ), sum = new Float32Array( n * n ), kind = new Uint8Array( n * n );
	for ( let j = 0; j < n; j ++ ) for ( let i = 0; i < n; i ++ ) {
		let c = 0, s = 0, lake = 0, river = 0, swamp = 0;
		for ( let v = 0; v < CELL; v ++ ) {
			const row = ( j * CELL + v ) * res + i * CELL;
			for ( let u = 0; u < CELL; u ++ ) {
				const b = body[ row + u ];
				if ( ! isFresh( b ) ) continue;
				c ++;
				s += level[ row + u ];
				if ( b === 2 ) lake ++; else if ( b === 5 ) swamp ++; else river ++;
			}
		}
		if ( ! c ) continue;
		const q = j * n + i;
		count[ q ] = c;
		sum[ q ] = s;
		kind[ q ] = lake >= river && lake >= swamp ? 1 : river >= swamp ? 2 : 3;
	}
	// the bodies: flood fill over cells of one kind and one level
	const owner = new Int32Array( n * n ).fill( - 1 ), bodies = [], stack = [];
	for ( let q0 = 0; q0 < n * n; q0 ++ ) {
		if ( ! count[ q0 ] || owner[ q0 ] >= 0 ) continue;
		const id = bodies.length, k0 = kind[ q0 ], l0 = sum[ q0 ] / count[ q0 ];
		let cells = 0, texels = 0, total = 0;
		owner[ q0 ] = id;
		stack.push( q0 );
		while ( stack.length ) {
			const q = stack.pop(), i = q % n, j = ( q - i ) / n;
			cells ++;
			texels += count[ q ];
			total += sum[ q ];
			for ( let dj = - 1; dj <= 1; dj ++ ) for ( let di = - 1; di <= 1; di ++ ) {
				const ii = i + di, jj = j + dj;
				if ( ii < 0 || jj < 0 || ii >= n || jj >= n ) continue;
				const p = jj * n + ii;
				if ( owner[ p ] >= 0 || ! count[ p ] || kind[ p ] !== k0 || Math.abs( sum[ p ] / count[ p ] - l0 ) > SAME_LEVEL ) continue;
				owner[ p ] = id;
				stack.push( p );
			}
		}
		bodies.push( { kind: k0 === 1 ? 'lake' : k0 === 2 ? 'river' : 'marsh', level: total / texels, cells } );
	}
	// each sheet reaches a little past its body's own cells: the smoothed weights (and so the drawn water) do
	for ( let m = 0; m < MARGIN; m ++ ) {
		const grown = [];
		for ( let j = 0; j < n; j ++ ) for ( let i = 0; i < n; i ++ ) {
			if ( owner[ j * n + i ] >= 0 ) continue;
			let o = - 1;
			for ( let dj = - 1; dj <= 1 && o < 0; dj ++ ) for ( let di = - 1; di <= 1 && o < 0; di ++ ) {
				const ii = i + di, jj = j + dj;
				if ( ii >= 0 && jj >= 0 && ii < n && jj < n ) o = owner[ jj * n + ii ];
			}
			if ( o >= 0 ) grown.push( j * n + i, o );
		}
		for ( let a = 0; a < grown.length; a += 2 ) owner[ grown[ a ] ] = grown[ a + 1 ];
	}
	// one quad per cell at its body's level; vertices shared within a body, so each body is one flat sheet
	const pos = [], idx = [], seen = new Map(), W = n + 1;
	const size = CELL * data.texel, origin = data.origin;
	const vertex = ( id, i, j ) => {
		const key = ( id * W + j ) * W + i;
		let v = seen.get( key );
		if ( v === undefined ) {
			v = pos.length / 3;
			seen.set( key, v );
			pos.push( origin + i * size, bodies[ id ].level, origin + j * size );
		}
		return v;
	};
	let quads = 0;
	for ( let j = 0; j < n; j ++ ) for ( let i = 0; i < n; i ++ ) {
		const id = owner[ j * n + i ];
		if ( id < 0 ) continue;
		const a = vertex( id, i, j ), b = vertex( id, i + 1, j ), c = vertex( id, i, j + 1 ), d = vertex( id, i + 1, j + 1 );
		idx.push( a, c, b, b, c, d );
		quads ++;
	}
	// no fresh water in this window: one empty triangle keeps the mesh (and its pipeline) alive, hidden
	if ( ! quads ) { pos.push( 0, 0, 0, 0, 0, 0, 0, 0, 0 ); idx.push( 0, 1, 2 ); }
	const geo = new BufferGeometry();
	geo.setAttribute( 'position', new Float32BufferAttribute( pos, 3 ) );
	geo.setIndex( idx );
	geo.computeBoundingSphere();
	return { geo, quads, bodies };
}
// The bodies' type weights at a local place: lake, river, swamp and their clamped sum — bilinear over the packed
// window texels, the same arithmetic as the shaders' terrainInland() on the same numbers.
function sampleWeights( data, x, z, out ) {
	out.lake = out.river = out.swamp = out.w = 0;
	const P = inlandWeights(), res = data.res;
	if ( ! P || P.length !== res * res * 4 ) return out;
	if ( x < data.origin || z < data.origin || x > data.origin + data.size || z > data.origin + data.size ) return out;
	const fx = Math.min( Math.max( ( x - data.origin ) / data.size * res - 0.5, 0 ), res - 1.001 );
	const fz = Math.min( Math.max( ( z - data.origin ) / data.size * res - 0.5, 0 ), res - 1.001 );
	const ix = Math.floor( fx ), iz = Math.floor( fz ), tx = fx - ix, tz = fz - iz;
	const a = ( iz * res + ix ) * 4, b = a + 4, c = a + res * 4, d = c + 4;
	const at = ( o ) => ( P[ a + o ] * ( 1 - tx ) + P[ b + o ] * tx ) * ( 1 - tz ) + ( P[ c + o ] * ( 1 - tx ) + P[ d + o ] * tx ) * tz;
	out.lake = at( 1 );
	out.river = at( 2 );
	out.swamp = at( 3 );
	out.w = Math.min( 1, Math.max( 0, out.lake + out.river + out.swamp ) );
	return out;
}
// the hydrology level field at a local place (nearest window texel)
function levelAt( data, x, z ) {
	const res = data.res;
	const i = Math.min( res - 1, Math.max( 0, Math.floor( ( x - data.origin ) / data.texel ) ) );
	const j = Math.min( res - 1, Math.max( 0, Math.floor( ( z - data.origin ) / data.texel ) ) );
	return data.fLevel[ j * res + i ] || 0;
}
export class WaterSheets {
	// scene: the scene; data: the terrain window (ArchipelagoData); terrainGPU: its GPU side; camera: for its far
	// plane; sceneRenderer: its opaque copy is what is seen through the water; clouds: their shadow on it (optional);
	// quality: 'light' | 'balanced' | 'high'
	// swellDir: the heading of the ocean swell ( x, z ) — the one the shore field was solved for
	constructor( { scene, data, terrainGPU, camera, sceneRenderer, clouds = null, quality = 'balanced', swellDir = null } ) {
		this.data = data;
		const kelpTier = KELP_TIERS[ quality ] || KELP_TIERS.balanced;
		this.murkStart = kelpTier.murkStart ?? MURK_START;
		this.murkEnd = kelpTier.murkEnd ?? MURK_END;
		const shared = this.shared = createWaterShared( { terrainGPU, sceneRenderer, clouds, quality } );
		this.params = shared.params;
		// ---- the sea: one sheet, one draw call
		const reach = Math.min( Math.max( ( camera && camera.far ) || 20000, 2000 ), 60000 ) * 0.98;
		this.seaMaterial = createSheetMaterial( { shared, fresh: false } );
		const tier = shared.tier;
		this.sea = new Mesh( buildSeaGeometry( reach, tier.spokes, tier.growth ), this.seaMaterial );
		this.params.fields.mesh.value.set( Math.max( tier.growth - 1, TAU / tier.spokes ), SEA_GROWTH_FAR - 1, SEA_MESH_NEAR, BEACH_LIFT );
		this.sea.name = 'SeaSheet';
		this.sea.frustumCulled = false; // it is always round the eye
		this.sea.castShadow = false;
		this.sea.receiveShadow = false;
		this.sea.renderOrder = SHEET_ORDER + 1;
		this.sea.layers.set( LAYERS.WATER ); // drawn in the scene's late pass, after the opaque copy is made
		scene.add( this.sea );
		// ---- every lake, river and marsh: one merged mesh, one more draw call
		const built = buildFreshGeometry( data );
		this.freshMaterial = createSheetMaterial( { shared, fresh: true } );
		this.fresh = new Mesh( built.geo, this.freshMaterial );
		this.fresh.name = 'FreshSheets';
		this.fresh.castShadow = false;
		this.fresh.receiveShadow = false;
		this.fresh.renderOrder = SHEET_ORDER;
		this.fresh.layers.set( LAYERS.WATER );
		this.fresh.visible = built.quads > 0;
		this.bodies = built.bodies;
		this.freshQuads = built.quads;
		scene.add( this.fresh );
		// ---- the sea state. The HUD's weather controls (islands/EnvControls.js) write into objects shaped like
		// isle23's ocean FFT and shore-wave systems; these are those shapes, and _advance() reads them.
		// storm ( 0 .. 1 ) and height ( sea1's wave-height factor, 0.2 .. 2.5 ) are the open sea: SeaState.js.
		this.seaState = {
			local: { windSpeed: 7, windDirection: 0, fetch: 120 },
			swell: { scale: 0.48 },
			choppiness: { value: SEA1.calm.chop },
			foamBias: { value: 0.55 },
			foamDecay: { value: 0.5 },
			storm: { value: 0 },
			height: { value: 1 },
			updateSpectrumUniforms() {},
		};
		// Tidewater's surf (ShoreWaves' own uniforms and defaults)
		this.shoreState = {
			amplitude: { value: SHORE.amp[ 0 ] }, period: { value: SHORE.period[ 0 ] }, gamma: { value: SHORE.gamma }, curl: { value: SHORE.curl },
			variation: { value: SHORE.variation }, breakSpan: { value: SHORE.breakSpan }, runup: { value: SHORE.runup }, enabled: { value: 1 },
		};
		// ---- the open sea's trains as surfaceAt() reads them (the shader's waveA / waveB, in double precision)
		const sd = swellDir || { x: - 0.12, y: - 1 };
		this.swellAngle = Math.atan2( sd.z !== undefined ? sd.z : sd.y, sd.x );
		this.seaAmp = new Float64Array( SEA_N );
		this.seaHs = 0;
		this.seaChop = 0;
		this.wave = { kx: new Float64Array( SEA_N ), kz: new Float64Array( SEA_N ), ph: new Float64Array( SEA_N ), a: new Float64Array( SEA_N ), ck: new Float64Array( SEA_N ) };
		this._theta = Float64Array.from( SEA_WAVES, ( w ) => - w.phase0 ); // phase = k . place - theta
		this._kvx = new Float64Array( SEA_N );
		this._kvz = new Float64Array( SEA_N );
		this._att = new Float64Array( SEA_N );
		this._windAng = null;
		this._ampKey = '';
		this._refVX = 0; // the eye, in true (virtual) coordinates: what direction changes turn about
		this._refVZ = 0;
		// ---- the surf's clock: wave count Phi, so that a wave's phase is Phi - T / period (T: the shore field)
		this.shoreField = null;
		this._phi = 0;
		this._shoreP = SHORE.period[ 0 ];
		this._shoreT0 = 0; // the field's arrival time at the eye's own shore (what period changes are taken about)
		this._shoreRef = null; // where that was read, in true coordinates
		this._sh = {};
		this._brk = {};
		this._p0 = {};
		this._p1 = {};
		this._sea = { h: 0, gx: 0, gz: 0 };
		this._shr = { h: 0, g: 0, dx: 1, dz: 0 };
		// the swell's trains as surfaceAt() reads them, and where everything has run to
		this.swell = SWELL_TRAINS.map( () => ( { kx: 0, kz: 0, phase: 0, amp: 0 } ) );
		this.swellAmp = 0;
		this._swellT = SWELL_TRAINS.map( ( t, i ) => i * 1.7 );
		this._seaScroll = SEA_LAYERS.map( ( l, i ) => i * 0.37 );
		this._freshScroll = FRESH_LAYERS.map( ( l, i ) => i * 0.53 );
		this._foamX = 0;
		this._foamZ = 0;
		this._surfT = 0;
		this._w = { lake: 0, river: 0, swamp: 0, w: 0 };
		this._s = {};
		// the water over the eye (see update)
		this.eye = { wet: false, under: false, surface: 0, level: 0, depth: 0, lake: 0, river: 0, swamp: 0, w: 0 };
		this._advance( 0 );
	}
	// the terrain window moved (a floating-origin shift refilled it): lay the fresh sheets out again
	rebuild() {
		const built = buildFreshGeometry( this.data );
		const old = this.fresh.geometry;
		this.fresh.geometry = built.geo;
		this.fresh.visible = built.quads > 0;
		this.bodies = built.bodies;
		this.freshQuads = built.quads;
		if ( old ) old.dispose();
	}
	// The whole of the water's motion, each frame: a few numbers into the shared uniform block.
	_advance( dt ) {
		const U = this.params.fields, S = this.seaState, data = this.data;
		const wind = G.windDir.value, speed = G.windSpeed.value || 0;
		const wa = Math.atan2( wind.y, wind.x );
		// the floating origin: the waves are a function of the true (virtual) place
		const ox = data.offsetX || 0, oz = data.offsetZ || 0;
		// ---- the open sea: sea1's storm sea as Gerstner trains. Amplitudes by the storm and the wave-height factor
		// (the trains share out exactly sea1's variance: 4 sqrt( sum a^2 / 2 ) is its Hs); headings with the ocean
		// swell and downwind; phases run on at each train's own deep-water speed.
		const storm = clamp( S.storm.value, 0, 1 ), hf = clamp( S.height.value, SEA1.heightMin, SEA1.heightMax );
		const key = storm.toFixed( 4 ) + '/' + hf.toFixed( 4 );
		if ( key !== this._ampKey ) {
			this._ampKey = key;
			seaAmplitudes( storm, hf, this.seaAmp );
			this.seaHs = seaHs( storm, hf );
		}
		const chop = this.seaChop = seaChop( Math.max( 0, S.choppiness.value ), this.seaHs, this.seaAmp );
		// the wind sea's heading follows the wind over a few seconds, and turns about the eye (below)
		if ( this._windAng === null ) this._windAng = wa;
		else this._windAng += wrapPi( wa - this._windAng ) * ( 1 - Math.exp( - dt / 2.5 ) );
		const W = this.wave, A4 = U.waveA.value, B4 = U.waveB.value;
		for ( let i = 0; i < SEA_N; i ++ ) {
			const T = SEA_WAVES[ i ], a = ( T.sys ? this._windAng : this.swellAngle ) + T.angle;
			const kx = Math.cos( a ) * T.k, kz = Math.sin( a ) * T.k, amp = this.seaAmp[ i ];
			// phase( place ) = k . place - theta. When the heading turns, theta takes up the difference AT THE EYE,
			// so the sea round it turns in place instead of sweeping past
			if ( this._seaInit ) this._theta[ i ] += ( kx - this._kvx[ i ] ) * this._refVX + ( kz - this._kvz[ i ] ) * this._refVZ;
			this._kvx[ i ] = kx;
			this._kvz[ i ] = kz;
			this._theta[ i ] = ( this._theta[ i ] + T.omega * dt ) % TAU;
			const ph = fract( ( kx * ox + kz * oz - this._theta[ i ] ) / TAU ) * TAU;
			W.kx[ i ] = kx; W.kz[ i ] = kz; W.ph[ i ] = ph; W.a[ i ] = amp; W.ck[ i ] = chop * amp / T.k;
			const o = i * 4;
			A4[ o ] = kx; A4[ o + 1 ] = kz; A4[ o + 2 ] = ph; A4[ o + 3 ] = amp;
			B4[ o ] = T.length; B4[ o + 1 ] = T.shoalDepth; B4[ o + 2 ] = chop * amp / T.k; B4[ o + 3 ] = amp * T.k;
		}
		this._seaInit = true;
		const caps = clamp( ( S.foamBias.value - 0.45 ) / 0.33, 0, 1 );
		U.sea.value.set( this.seaHs, storm, 1 / Math.max( this.seaHs, 0.3 ), 0.35 + 0.35 * caps );
		// ---- the surf: Tidewater's shore waves. A wave's phase is Phi - T / period; a change of period is taken
		// about the arrival time at the eye's own shore, so the waves there stretch instead of racing
		const SH = this.shoreState;
		const period = clamp( SH.period.value, 4, 20 ), surfAmp = clamp( SH.amplitude.value, 0, SHORE.ampMax );
		if ( period !== this._shoreP ) {
			this._phi += this._shoreT0 * ( 1 / period - 1 / this._shoreP );
			this._shoreP = period;
		}
		this._phi = ( ( this._phi + dt / period ) % SHORE.wrap + SHORE.wrap ) % SHORE.wrap;
		this.surfAmp = surfAmp;
		U.shoreA.value.set( period, surfAmp, SH.variation.value, clamp( SH.gamma.value, 0.3, 1.5 ) );
		U.shoreB.value.set( SH.breakSpan.value, SH.curl.value, SH.runup.value, this.shoreField ? SH.enabled.value : 0 );
		U.shoreC.value.set( this._phi * period, wrapS( ox ), wrapS( oz ), swashTop( surfAmp, SH.runup.value ) );
		// (each part of a crest is known by its place along the incoming swell's crest: WaveWGSL.js shorePhaseAt)
		U.shoreD.value.set( 0, SHORE.dryTime, - Math.sin( this.swellAngle ), Math.cos( this.swellAngle ) );
		// ---- fresh water's swell: taller with the Swell control, the wind and the fetch
		const amp = clamp( ( 0.05 + 0.4 * S.swell.scale + 0.012 * speed ) * ( 0.85 + 0.15 * Math.min( 1, S.local.fetch / 300 ) ), 0.03, 1.2 );
		this.swellAmp = amp;
		SWELL_TRAINS.forEach( ( T, i ) => {
			const a = wa + T.angle, k = TAU / T.length, kx = Math.cos( a ) * k, kz = Math.sin( a ) * k;
			this._swellT[ i ] = ( this._swellT[ i ] + Math.sqrt( 9.81 * k ) * SWELL_SPEED * dt ) % TAU;
			const s = this.swell[ i ];
			s.kx = kx;
			s.kz = kz;
			// sin( k . ( p + origin ) - omega t ): runs downwind
			s.phase = fract( ( kx * ox + kz * oz ) / TAU ) * TAU - this._swellT[ i ];
			s.amp = T.share * amp;
			U[ 'swell' + i ].value.set( kx, kz, s.phase, s.amp );
		} );
		// ---- the layers of the baked wind sea: steeper and faster with the wind
		const drift = 0.75 + speed * 0.035;
		const layer = ( L, i, scroll, gain ) => {
			const a = wa + L.angle, c = Math.cos( a ), s = Math.sin( a ), inv = 1 / L.tile;
			scroll[ i ] = fract( scroll[ i ] + L.speed * drift * dt * inv );
			// uv = R( a ) ( p + origin ) / tile - scroll: the pattern slides toward +u, downwind
			return [ c, s, inv, L.gain * gain, fract( ( c * ox + s * oz ) * inv - scroll[ i ] ), fract( ( c * oz - s * ox ) * inv ) ];
		};
		const seaGain = clamp( 0.45 + speed / 11, 0.45, 2.0 ) * clamp( S.choppiness.value, 0.5, 1.4 );
		const sea = SEA_LAYERS.map( ( L, i ) => layer( L, i, this._seaScroll, seaGain ) );
		sea.forEach( ( l, i ) => U[ 'layer' + i ].value.set( l[ 0 ], l[ 1 ], l[ 2 ], l[ 3 ] ) );
		U.layerOff01.value.set( sea[ 0 ][ 4 ], sea[ 0 ][ 5 ], sea[ 1 ][ 4 ], sea[ 1 ][ 5 ] );
		U.layerOff2.value.set( sea[ 2 ][ 4 ], sea[ 2 ][ 5 ], 0, 0 );
		const freshGain = clamp( 0.6 + speed / 14, 0.6, 1.6 );
		const fresh = FRESH_LAYERS.map( ( L, i ) => layer( L, i, this._freshScroll, freshGain ) );
		fresh.forEach( ( l, i ) => U[ 'fresh' + i ].value.set( l[ 0 ], l[ 1 ], l[ 2 ], l[ 3 ] ) );
		U.freshOff.value.set( fresh[ 0 ][ 4 ], fresh[ 0 ][ 5 ], fresh[ 1 ][ 4 ], fresh[ 1 ][ 5 ] );
		// ---- foam: the lace drifts downwind (its 12.8 m tile divides the origin's 256 m steps: it stays put);
		// whitecaps by the Whitecaps control and the wind; the surf by the Surf control and its period
		this._foamX = fract( this._foamX - wind.x * ( 0.12 + speed * 0.018 ) * dt / 12.8 );
		this._foamZ = fract( this._foamZ - wind.y * ( 0.12 + speed * 0.018 ) * dt / 12.8 );
		U.foamDrift.value.set( this._foamX, this._foamZ );
		U.caps.value = caps;
		U.surf.value = clamp( surfAmp * 1.7, 0, 1.6 );
		this._surfT = fract( this._surfT + dt / Math.max( 3, period * 1.25 ) );
		U.surfPhase.value = this._surfT;
	}
	// The travel-time field the surf runs on (world/ShoreField.js), after prepareShoreField(). Called at load and
	// each time the terrain window is refilled: the new field's arrival times differ from the old one's by a
	// constant near any one shore, and the clock takes that up at the eye's shore — its waves do not skip.
	setShoreField( field ) {
		if ( field && ! field.prepared ) prepareShoreField( field );
		if ( field && this.shoreField && this._shoreRef ) {
			const data = this.data, sh = sampleShoreField( field, this._shoreRef.x - ( data.offsetX || 0 ), this._shoreRef.z - ( data.offsetZ || 0 ), this._sh );
			if ( sh.valid ) {
				this._phi += ( sh.T - this._shoreT0 ) / this._shoreP;
				this._shoreT0 = sh.T;
			}
		}
		this.shoreField = field || null;
		this._shoreRef = null;
	}
	// the field's arrival time at the eye, or at the nearest place round it where the swell arrives at all
	_trackShore( x, z ) {
		const f = this.shoreField;
		if ( ! f ) return;
		const data = this.data, sh = this._sh;
		let fx = x, fz = z, ok = sampleShoreField( f, x, z, sh ).valid;
		for ( let ring = 0; ring < 3 && ! ok; ring ++ ) {
			const r = [ 40, 120, 320 ][ ring ];
			for ( let q = 0; q < 8 && ! ok; q ++ ) {
				fx = x + Math.cos( q * Math.PI / 4 ) * r;
				fz = z + Math.sin( q * Math.PI / 4 ) * r;
				ok = sampleShoreField( f, fx, fz, sh ).valid;
			}
		}
		if ( ! ok ) return;
		this._shoreT0 = sh.T;
		this._shoreRef = { x: fx + ( data.offsetX || 0 ), z: fz + ( data.offsetZ || 0 ) };
	}
	// The open sea's trains at a place, over still water this deep: out.h height, out.gx / out.gz slope. A
	// Gerstner train moves water sideways, so the parcel standing at ( x, z ) rests somewhere else: found by a
	// few fixed-point steps. Term for term the shaders' seaDisplace / seaSurface.
	_seaAt( x, z, depth, out ) {
		const W = this.wave, att = this._att;
		let sumA = 0;
		for ( let i = 0; i < SEA_N; i ++ ) { att[ i ] = sstep( 0, SEA_WAVES[ i ].shoalDepth, depth ); sumA += W.a[ i ] * att[ i ]; }
		const lim = Math.min( 1, SEA_TROUGH_SHARE * Math.max( depth, 0 ) / ( sumA + 1e-3 ) );
		out.h = out.gx = out.gz = 0;
		if ( lim <= 0 || sumA <= 1e-6 ) return out;
		let px = x, pz = z;
		for ( let it = 0; it < 3; it ++ ) {
			let dx = 0, dz = 0;
			for ( let i = 0; i < SEA_N; i ++ ) {
				const s = Math.sin( W.kx[ i ] * px + W.kz[ i ] * pz + W.ph[ i ] ) * W.ck[ i ] * att[ i ];
				dx -= W.kx[ i ] * s;
				dz -= W.kz[ i ] * s;
			}
			px = x - dx * lim;
			pz = z - dz * lim;
		}
		let h = 0, hx = 0, hz = 0, sxx = 0, szz = 0, sxz = 0;
		for ( let i = 0; i < SEA_N; i ++ ) {
			const kx = W.kx[ i ], kz = W.kz[ i ], th = kx * px + kz * pz + W.ph[ i ], sn = Math.sin( th ), cs = Math.cos( th );
			const a = W.a[ i ] * att[ i ], q = W.ck[ i ] * cs * att[ i ];
			h += a * cs;
			hx -= kx * a * sn;
			hz -= kz * a * sn;
			sxx += kx * kx * q;
			szz += kz * kz * q;
			sxz += kx * kz * q;
		}
		hx *= lim; hz *= lim; sxx *= lim; szz *= lim; sxz *= lim;
		const jac = Math.max( ( 1 - sxx ) * ( 1 - szz ) - sxz * sxz, 0.2 );
		out.h = h * lim;
		out.gx = ( hx * ( 1 - szz ) + hz * sxz ) / jac;
		out.gz = ( hz * ( 1 - sxx ) + hx * sxz ) / jac;
		return out;
	}
	// Tidewater's shore wave at a place (the shaders' shoreWave): out.h height, out.g its slope along the wave's
	// heading ( out.dx, out.dz ). The water shown at a fixed point is the parcel resting a little up-wave of it.
	_shoreAt( x, z, depth, out ) {
		out.h = out.g = 0;
		const f = this.shoreField, SH = this.shoreState;
		if ( ! f || depth >= SHORE.deep || depth <= - 0.25 || SH.enabled.value <= 0 ) return out;
		const sh = sampleShoreField( f, x, z, this._sh );
		if ( ! sh.valid || sh.exposure <= 1e-4 ) return out;
		const env = ( 1 - sstep( 13, SHORE.deep, depth ) ) * sstep( - 0.25, 0.05, depth ) * clamp( sh.exposure * 1.4, 0, 1 ) * SH.enabled.value;
		if ( env <= 0 ) return out;
		const data = this.data, dx = sh.dx / sh.exposure, dz = sh.dz / sh.exposure, P = this._shoreP;
		const along = ( x + wrapS( data.offsetX || 0 ) ) * - Math.sin( this.swellAngle ) + ( z + wrapS( data.offsetZ || 0 ) ) * Math.cos( this.swellAngle );
		const lam = Math.sqrt( clamp( depth, 0.3, 25 ) * GRAV ) * P;
		const s = this._phi - sh.T / P + shoreWobble( along );
		const m = Math.floor( s + 0.5 ), u = s - m;
		const S = this._surf || ( this._surf = {} );
