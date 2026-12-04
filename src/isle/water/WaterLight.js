// Light under water: isle23's ocean/UnderwaterLighting.js + Caustics.js + freshwater/FreshLight.js, cheaply.
//
// isle23 baked the wave field into four camera-centred maps every frame (two compute passes), splatted the sun's
// light through the real surface for the sea's caustics (more compute passes), and drew fresh water's net with an
// iterated sine pattern in every pixel. Here the same lighting model is two hooks into the scene's lighting and
// two samples of a texture baked once at load:
//
//   direct sun    under water it is dimmed along its own refracted way down through the water column
//                 (Beer-Lambert, per colour channel, by the absorption and scattering of the water it is in: the
//                 sea's, or the lake's, river's or marsh's own), so sand goes turquoise then blue with depth,
//                 a river bed olive, a marsh bed tea-brown — and it is gathered into the dancing net of caustics.
//   caustics      the baked net (WaterBake.js, fx texture, red), looked up where each point's light came in
//                 through the surface (traced up the refracted sun ray, so the net lies true on the bed, the
//                 rocks, the hull and the plants), twice, at two sizes drifting two ways: the darker of the two
//                 looks. Threads cross, open and close like the real thing, and nothing is computed. The mip
//                 level is chosen from the pixel's footprint, and finer than a pixel the net melts into its own
//                 average. It moves light about and adds none: its mean is one.
//   ambient       skylight dimmed and tinted with depth the same way.
//
// Above the water nothing here runs: the hooks are one comparison with the sea level. (isle25's hydrology keeps
// every lake, river and marsh at sea level — data.fLevel is identically 0 — so one level serves all the water.)
import { ShaderModule, UniformBlock } from '../engine/gpu/Shader.js';
import { commonModule } from '../engine/render/wgsl/common.js';
import { surfaceModule, SceneLighting } from '../engine/render/wgsl/lighting.js';
import { Vector4 } from '../engine/math/index.js';
import { getWaterTextures, waterFxModule, CAUSTIC_MAX, BAKE_N } from './WaterBake.js';
// the two looks at the net: metres to a tile (both divide the floating origin's 256 m steps, so the net stays
// where it is when the origin moves) and how they drift (tiles a second)
const TILE_A = 256 / 32, TILE_B = 256 / 23;
const DRIFT_A = [ 0.021, 0.013 ], DRIFT_B = [ - 0.017, 0.019 ];
// how much of the light between the threads the net gathers into them (isle23's NET_MEAN * NET_GAIN)
const NET_SHARE = 0.32;
// how strongly each water's net shows: a river's broken surface a little less, a stained marsh's half
const NET_POWER = { lake: 1.0, river: 0.85, swamp: 0.5 };
const f = ( x ) => Number( x ).toFixed( 6 );
const fract = ( x ) => x - Math.floor( x );
// terrainGPU: the terrain's GPU side (terrainInland and the waters' optics); clouds: optional, their shadow on
// what lies under water. Returns { strength: { value }, update( dt ) } — strength is the Caustics control.
export function installWaterLight( { terrainGPU, clouds = null } ) {
	const baked = getWaterTextures();
	const mean = Math.max( baked.stats.fx.causticMean, 1e-4 );
	const params = new UniformBlock( 'WaterLightParams', {
		drift: [ 'vec4f', new Vector4() ], // where the two looks have drifted to
		strength: [ 'f32', 1 ],
	}, { label: 'waterLight' } );
	const cloudsOn = !! ( clouds && clouds.module );
	const direct = new ShaderModule( {
		name: 'hook-directModulation-water',
		deps: [ commonModule, surfaceModule, terrainGPU.module, waterFxModule(), ...( cloudsOn ? [ clouds.module ] : [] ) ],
		uniforms: params,
		uniformName: 'waterLight',
		code: /* wgsl */`
// What the water takes from light passing through it, per metre, and whose water it is. The direct and the
// ambient hook ask for the same point: the last answer is remembered.
var<private> wlMemoXZ: vec2f = vec2f( 3.0e38 );
var<private> wlMemoSig: vec3f = vec3f( 0.0 );
var<private> wlMemoInl: vec4f = vec4f( 0.0 );
fn wlSigma( xz: vec2f ) -> vec3f {
	if ( all( xz == wlMemoXZ ) ) { return wlMemoSig; }
	let inl = terrainInland( xz );
	wlMemoXZ = xz;
	wlMemoInl = inl;
	// (an eye under the surface is given a clearer water of the same colour: InlandWater's INLAND_DIVE)
	wlMemoSig = ( terrainInlandAbsorption( inl, frame.waterAbsorption ) + terrainInlandScattering( inl, frame.waterScattering ) ) * mix( 1.0, terrainInlandClarity( inl ), frame.cameraUnderwater );
	return wlMemoSig;
}
// The caustic net at P, d metres under the surface: a factor on the direct light with a mean of one.
fn wlCaustics( P: vec3f, d: f32 ) -> vec3f {
	// up the sun's own way through the water to where this light came in
	let toSun = - refract( - frame.sunDir, vec3f( 0.0, 1.0, 0.0 ), 1.0 / 1.333 );
	let q = P.xz + toSun.xz * ( d / max( toSun.y, 0.25 ) );
	// the pixel's footprint here (derivatives taken by shadeSurface, ahead of its branches)
	let foot = max( length( lightDPdx ), length( lightDPdy ) );
	let lod = log2( max( foot * ${ f( BAKE_N / TILE_A ) }, 1.0 ) );
	let a = textureSampleLevel( waterFxTex, smpLinearRepeat, q * ${ f( 1 / TILE_A ) } + waterLight.drift.xy, lod ).r;
	let b = textureSampleLevel( waterFxTex, smpLinearRepeat, q * ${ f( 1 / TILE_B ) } + waterLight.drift.zw, lod ).r;
	let m = min( a, b );
	// finer than the pixel it is seen through: its average
	let seen = 1.0 - smoothstep( 0.06, 0.4, foot );
	let net = mix( 1.0, min( m * m * ${ f( CAUSTIC_MAX / mean ) }, 12.0 ), seen );
	let inl = wlMemoInl;
	let power = mix( 1.0, ( inl.x * ${ f( NET_POWER.lake ) } + inl.y * ${ f( NET_POWER.river ) } + inl.z * ${ f( NET_POWER.swamp ) } ) / max( inl.x + inl.y + inl.z, 1e-3 ), inl.w );
	// soft just under the surface; lost in the scatter far down; gone with the sun
	let formed = smoothstep( 0.04, 0.9, d ) * ( 1.0 - smoothstep( 7.0, 16.0, d ) * 0.6 ) * sat( frame.sunDir.y * 6.0 ) * power * waterLight.strength;
	// the colours part a little the deeper the light has come
	let split = min( d * 0.04, 0.12 );
	return max( vec3f( 1.0 ) + vec3f( 1.0 + split, 1.0, 1.0 - split ) * ( ( net - 1.0 ) * ${ f( NET_SHARE ) } * formed ), vec3f( 0.25 ) );
}
fn hookDirectModulation( P: vec3f, N: vec3f ) -> vec3f {
#if IS_WATER
	return vec3f( 1.0 );
#else
#if UNDERWATER_LIGHTING != 0
	let d = frame.seaLevel - P.y;
	if ( d > 0.0 ) {
		let Ls = refract( - frame.sunDir, vec3f( 0.0, 1.0, 0.0 ), 1.0 / 1.333 );
		var lit = exp( - wlSigma( P.xz ) * ( d / max( - Ls.y, 0.15 ) ) );
#if UNDERWATER_LIGHTING == 2
		lit *= wlCaustics( P, d );
#endif
${ cloudsOn ? '\t\tlit *= cloudsShadow( P.xz );' : '' }
		return mix( vec3f( 1.0 ), lit, smoothstep( 0.0, 0.08, d ) );
	}
#endif
	return vec3f( 1.0 );
#endif
}
`,
	} );
	const ambient = new ShaderModule( {
		name: 'hook-ambientModulation-water',
		deps: [ direct ],
		code: /* wgsl */`
fn hookAmbientModulation( P: vec3f, N: vec3f ) -> vec3f {
#if IS_WATER
	return vec3f( 1.0 );
#else
#if UNDERWATER_LIGHTING != 0
	let d = frame.seaLevel - P.y;
	if ( d > 0.0 ) {
		// diffuse downwelling light: effective path ~1.2 x depth, plus a little in-scattered blue
		let atten = exp( - wlSigma( P.xz ) * ( d * 1.2 ) ) * 0.85 + vec3f( 0.0, 0.02, 0.04 ) * exp( d * -0.1 );
		return mix( vec3f( 1.0 ), atten, smoothstep( 0.0, 0.1, d ) );
	}
#endif
	return vec3f( 1.0 );
#endif
}
`,
	} );
	SceneLighting.set( 'directModulation', direct );
	SceneLighting.set( 'ambientModulation', ambient );
	const drift = [ 0, 0, 0.31, 0.67 ];
	return {
		params,
		strength: params.fields.strength,
		direct,
		ambient,
		// the net drifts: four numbers a frame
		update( dt ) {
			drift[ 0 ] = fract( drift[ 0 ] + DRIFT_A[ 0 ] * dt );
			drift[ 1 ] = fract( drift[ 1 ] + DRIFT_A[ 1 ] * dt );
			drift[ 2 ] = fract( drift[ 2 ] + DRIFT_B[ 0 ] * dt );
			drift[ 3 ] = fract( drift[ 3 ] + DRIFT_B[ 1 ] * dt );
			params.fields.drift.value.set( drift[ 0 ], drift[ 1 ], drift[ 2 ], drift[ 3 ] );
		},
	};
}
