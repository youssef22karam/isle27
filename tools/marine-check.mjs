// End-to-end WebGPU pipeline, triangle-budget & horizon-culling check for Marine (seakelp).
// Run: WEBGPU_NODE=/path/to/webgpu/index.js node tools/marine-check.mjs
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = join( dirname( fileURLToPath( import.meta.url ) ), '..' );
const src = ( p ) => pathToFileURL( join( root, 'src/isle', p ) ).href;

let dawn = null;
for ( const id of [ process.env.WEBGPU_NODE, 'webgpu' ].filter( Boolean ) ) {
	try { dawn = await import( id.startsWith( '/' ) ? pathToFileURL( id ).href : id ); break; } catch ( e ) { /* next */ }
}
if ( ! dawn ) {
	console.error( 'Need Dawn node `webgpu` bindings (set WEBGPU_NODE).' );
	process.exit( 1 );
}
Object.assign( globalThis, dawn.globals );
const gpu = dawn.create( [ 'backend=null' ] );
if ( ! gpu.getPreferredCanvasFormat ) gpu.getPreferredCanvasFormat = () => 'bgra8unorm';
Object.defineProperty( globalThis, 'navigator', { value: { gpu }, configurable: true } );

const { GPU } = await import( src( 'engine/gpu/GPU.js' ) );
await GPU.init( { headless: true } );
const device = GPU.device;
await import( src( 'engine/render/Frame.js' ) );
const { setFrameCamera, G } = await import( src( 'engine/render/Frame.js' ) );
const { PerspectiveCamera } = await import( src( 'engine/scene/Camera.js' ) );
const { Scene } = await import( src( 'engine/scene/Scene.js' ) );
const { MeshRenderer } = await import( src( 'engine/render/MeshRenderer.js' ) );
const { SceneRenderer } = await import( src( 'engine/render/SceneRenderer.js' ) );
const { Marine } = await import( src( 'marine/Marine.js' ) );
const { buildChunkTerrain, populateChunk } = await import( src( 'marine/SeakelpWorld.js' ) );
const { NX_C, NY_C, NZ_C, VS, OY_REL, CHUNK_W, SUBCELLS } = await import( src( 'marine/SeakelpMath.js' ) );

// Synthetic realistic multi-depth seabed (shallow reef -14m to kelp basin -34m)
function makeOceanData( floorY = - 28 ) {
	return {
		size: 2048, res: 256, texel: 8, origin: - 1024, offsetX: 0, offsetZ: 0,
		heightAt( x, z ) { return floorY + Math.sin( x * 0.025 ) * 4 + Math.cos( z * 0.02 ) * 4; },
		worldSample( vx, vz, out ) {
			out.h = floorY + Math.sin( vx * 0.025 ) * 4 + Math.cos( vz * 0.02 ) * 4;
			out.wet = 0; out.swamp = 0; out.fresh = 0; out.body = 1; out.level = 0; out.seaDist = 100;
			return out;
		},
	};
}

// Build a real populated chunk (CPU synthetic density matching underwater canyons/mesas, real GPU buffers)
function injectRealChunk( marine, cx, cz, floorY = - 28 ) {
	const D = new Float32Array( NX_C * NY_C * NZ_C );
	const baseGrid = new Float32Array( NX_C * NZ_C * 2 );
	const x0 = cx * CHUNK_W, z0 = cz * CHUNK_W;
	for ( let iz = 0; iz < NZ_C; iz ++ ) for ( let ix = 0; ix < NX_C; ix ++ ) {
		const vx = x0 + ( ix - 2 ) * VS, vz = z0 + ( iz - 2 ) * VS;
		const k = ( ix + NX_C * iz ) * 2;
		baseGrid[ k ] = floorY + Math.sin( vx * 0.025 ) * 4 + Math.cos( vz * 0.02 ) * 4;
		baseGrid[ k + 1 ] = 1.0;
	}
	for ( let iz = 0; iz < NZ_C; iz ++ ) for ( let iy = 0; iy < NY_C; iy ++ ) for ( let ix = 0; ix < NX_C; ix ++ ) {
		const relY = OY_REL + iy * VS;
		const bump = Math.sin( ix * 0.14 ) * Math.cos( iz * 0.13 ) * 4.5 + ( Math.hypot( ix - 50, iz - 50 ) < 14 ? 14 : 0 );
		D[ ix + NX_C * ( iy + NY_C * iz ) ] = bump - relY;
	}
	const T = buildChunkTerrain( D.slice(), baseGrid, cx, cz );
	const Wd = populateChunk( D, T, baseGrid, cx, cz, 0, marine.LV, marine.THIN );
	const BU = GPUBufferUsage;
	const vbTerrain = marine._buf( new Uint8Array( T.vb ), BU.VERTEX );
	const ibTerrain = marine._buf( T.ib, BU.INDEX );
	const nSolid = Wd.solids.nSolid;
	const solidData = new Float32Array( ( nSolid + 1 ) * 12 );
	solidData.set( Wd.solids.data );
	solidData.set( [ 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0 ], nSolid * 12 );
	const ibSolids = marine._buf( solidData, BU.VERTEX );
	const ibChunk = Wd.chunks.map( ( ch ) => marine._buf( ch.data, BU.VERTEX ) );
	const ibProp = Wd.props.map( ( prp ) => marine._buf( prp.data, BU.VERTEX ) );
	const ibBig = marine._buf( new Uint8Array( Wd.big.buf ), BU.VERTEX );
	const ibBigF = marine._buf( new Uint8Array( Wd.bigF.buf ), BU.VERTEX );
	const ibCols = marine._buf( new Uint8Array( Wd.cols.buf ), BU.VERTEX );
	const ibSmall = marine._buf( new Uint8Array( Wd.small.buf ), BU.VERTEX );
	const ibFish = marine._buf( Wd.fish, BU.VERTEX );
	const ibManta = marine._buf( Wd.mantas, BU.VERTEX );
	const ibGl = marine._buf( Wd.glints.data, BU.VERTEX );
	let yMin = 1e9, yMax = - 1e9, floorMax = - 1e9;
	for ( let i = 0; i < SUBCELLS * SUBCELLS; i ++ ) {
		if ( T.lo[ i ] < yMin ) yMin = T.lo[ i ];
		if ( T.hi[ i ] > yMax ) yMax = T.hi[ i ];
		if ( T.hi[ i ] > floorMax ) floorMax = T.hi[ i ];
		if ( Wd.big.lo[ i ] < yMin ) yMin = Wd.big.lo[ i ];
		if ( Wd.big.hi[ i ] > yMax ) yMax = Wd.big.hi[ i ];
		if ( Wd.cols.lo[ i ] < yMin ) yMin = Wd.cols.lo[ i ];
		if ( Wd.cols.hi[ i ] > yMax ) yMax = Wd.cols.hi[ i ];
	}
	const key = `${ cx },${ cz }`;
	marine.chunksMap.set( key, {
		cx, cz, key, empty: false, x0: T.x0, z0: T.z0, ox: T.ox, oz: T.oz, yMin, yMax, floorMax,
		colD: T.colD, baseGrid: T.baseGrid,
		T: { start: T.start, lo: T.lo, hi: T.hi, ni: T.ni },
		Wd: { solids: { ranges: Wd.solids.ranges, nSolid }, chunks: Wd.chunks, props: Wd.props, big: Wd.big, bigF: Wd.bigF, cols: Wd.cols, small: Wd.small, glints: Wd.glints, nFish: Wd.nFish, nManta: Wd.nManta },
		vbTerrain, ibTerrain, ibSolids, ibChunk, ibProp, ibBig, ibBigF, ibCols, ibSmall, ibFish, ibManta, ibGl,
		_slot: 0, _dist2: 0, _dmin2: 0,
	} );
}

let failed = 0;
const W = 1280, H = 720;

for ( const quality of [ 'light', 'balanced', 'high' ] ) {
	device.pushErrorScope( 'validation' );
	const data = makeOceanData( - 28 );
	const scene = new Scene();
	const camera = new PerspectiveCamera( 62, W / H, 0.1, 20000 );
	const mr = new MeshRenderer();
	const sr = new SceneRenderer( mr, scene, camera );
	sr.depthHalf = false;
	sr.setSize( 128, 72 );
	const marine = new Marine( { scene, data, quality } );
	sr.onOpaqueEarly = ( rp ) => marine.drawOpaque( rp );
	sr.onOpaquePass = ( rp ) => marine.drawGlints( rp );

	// Populate a full 5x5 grid of chunks around (0,0) (-144m .. +216m)
	for ( let dz = - 2; dz <= 2; dz ++ ) for ( let dx = - 2; dx <= 2; dx ++ ) injectRealChunk( marine, dx, dz, - 28 );

	const runCase = async ( label, pos, lookAt, under, inlandDive = false ) => {
		GPU.beginFrame();
		G.time.value += 1 / 60;
		G.seaLevel.value = 0;
		G.cameraUnderwater.value = under ? 1 : 0;
		camera.position.set( ...pos );
		camera.lookAt( ...lookAt );
		camera.updateMatrixWorld();
		setFrameCamera( camera, 128, 72 );
		marine.update( 1 / 60, camera, true, inlandDive );
		marine.prepareRender( GPU.getEncoder(), camera );
		sr.render();
		GPU.submit();
		await GPU.pipelinesReady();
		await device.queue.onSubmittedWorkDone();
		return { tris: marine.frameTris, draws: marine.drawCalls, act: marine.activeChunks.length, vis: marine.visChunks.length };
	};

	const uwHoriz = await runCase( 'underwater horiz', [ 36, - 18, 36 ], [ 36, - 18, 136 ], true );
	const uwDown = await runCase( 'underwater reef', [ 36, - 10, 36 ], [ 36, - 28, 76 ], true );
	const abvShallow = await runCase( 'above water looking down', [ 36, 4, 36 ], [ 36, - 14, 70 ], false );
	const abvSky = await runCase( 'above horizon (sky +37 deg)', [ 36, 4, 36 ], [ 36, 80, 136 ], false );
	const inland = await runCase( 'inland lake dive', [ 36, - 3, 36 ], [ 36, - 3, 136 ], true, true );
	const scope = await device.popErrorScope();

	console.log( `\n=== Quality: ${ quality.toUpperCase()} (reach=${ marine.baseReach }m, murkEnd=${ marine.murkEnd }m, aboveReach=${ marine.aboveReach }m, shadow=${ marine.SHADOW }) ===` );
	console.log( `  underwater horizontal : ${ ( uwHoriz.tris / 1e6 ).toFixed( 2 ) } M tris | ${ uwHoriz.draws } draws | vis ${ uwHoriz.vis }/${ uwHoriz.act } chunks` );
	console.log( `  underwater reef angle : ${ ( uwDown.tris / 1e6 ).toFixed( 2 ) } M tris | ${ uwDown.draws } draws | vis ${ uwDown.vis }/${ uwDown.act } chunks` );
	console.log( `  above water (reef)    : ${ ( abvShallow.tris / 1e6 ).toFixed( 2 ) } M tris | ${ abvShallow.draws } draws | vis ${ abvShallow.vis }/${ abvShallow.act } chunks` );
	console.log( `  above horizon (sky)   : ${ ( abvSky.tris / 1e6 ).toFixed( 2 ) } M tris | ${ abvSky.draws } draws | vis ${ abvSky.vis }/${ abvSky.act } chunks` );
	console.log( `  inland freshwater dive: ${ ( inland.tris / 1e6 ).toFixed( 2 ) } M tris | ${ inland.draws } draws | vis ${ inland.vis }/${ inland.act } chunks` );

	if ( scope ) { failed ++; console.error( `FAIL WebGPU validation (${ quality }):`, scope.message.slice( 0, 700 ) ); }
	const maxUw = Math.max( uwHoriz.tris, uwDown.tris );
	const limit = quality === 'light' ? 1.0e6 : quality === 'balanced' ? 1.5e6 : 2.0e6;
	if ( maxUw > limit ) { failed ++; console.error( `FAIL ${ quality } underwater triangles ${ ( maxUw / 1e6 ).toFixed( 2 ) }M > ${ ( limit / 1e6 ).toFixed( 2 ) }M` ); }
	if ( abvSky.tris !== 0 ) { failed ++; console.error( `FAIL ${ quality } above-horizon rendered ${ abvSky.tris } tris (expected 0)` ); }
	if ( inland.tris !== 0 ) { failed ++; console.error( `FAIL ${ quality } inland freshwater dive rendered ${ inland.tris } tris (expected 0)` ); }

	for ( const ch of marine.chunksMap.values() ) marine.destroyChunk( ch );
}

// Test above-water deep abyssal ocean culling (-85m) & no streaming over deep ocean from air
{
	const deepData = makeOceanData( - 85 );
	const scene = new Scene();
	const camera = new PerspectiveCamera( 62, W / H, 0.1, 20000 );
	const marine = new Marine( { scene, data: deepData, quality: 'light' } );
	injectRealChunk( marine, 0, 0, - 85 );
	G.cameraUnderwater.value = 0;
	camera.position.set( 36, 3, 36 );
	camera.lookAt( 36, - 20, 90 );
	camera.updateMatrixWorld();
	marine.update( 1 / 60, camera, false, false );
	const deepVis = marine.visChunks.length;
	console.log( `\n=== Above-water deep ocean (-85m): visChunks=${ deepVis }, chunksMap=${ marine.chunksMap.size } ===` );
	if ( deepVis !== 0 ) { failed ++; console.error( `FAIL deep ocean above water rendered ${ deepVis } chunks` ); }
	if ( marine.streamingBusy ) { failed ++; console.error( 'FAIL deep ocean above water triggered chunk streaming' ); }
	for ( const ch of marine.chunksMap.values() ) marine.destroyChunk( ch );
}

// Test view-cone streaming: camera looking +Z must NEVER stream chunks strictly behind it (-Z at >36m)
{
	const reefData = makeOceanData( - 16 );
	const scene = new Scene();
	const camera = new PerspectiveCamera( 62, W / H, 0.1, 20000 );
	const marine = new Marine( { scene, data: reefData, quality: 'light' } );
	const requested = [];
	marine.buildChunk = async ( cx, cz ) => { requested.push( [ cx, cz ] ); marine.chunksMap.set( `${ cx },${ cz }`, { cx, cz, empty: true } ); };
	marine.buildGap = 0;
	G.cameraUnderwater.value = 1;
	camera.position.set( 36, - 8, 36 );
	camera.lookAt( 36, - 8, 200 ); // looking strictly +Z
	camera.updateMatrixWorld();
	for ( let step = 0; step < 30; step ++ ) {
		marine._tick = 0;
		marine.update( 1 / 60, camera, false, false );
		await new Promise( ( r ) => setTimeout( r, 1 ) );
	}
	const behindLoaded = requested.filter( ( [ , cz ] ) => cz <= - 2 );
	const beyondHorizon = requested.filter( ( [ cx, cz ] ) => Math.hypot( Math.max( cx * 72 - 36, 36 - ( cx + 1 ) * 72, 0 ), Math.max( cz * 72 - 36, 36 - ( cz + 1 ) * 72, 0 ) ) >= marine.baseReach );
	console.log( `\n=== View-cone streaming (+Z gaze, Light reach=${ marine.baseReach }m): loaded ${ requested.length } chunks, behind=${ behindLoaded.length }, beyondHorizon=${ beyondHorizon.length } ===` );
	if ( behindLoaded.length > 0 ) { failed ++; console.error( 'FAIL loaded chunks behind camera:', behindLoaded ); }
	if ( beyondHorizon.length > 0 ) { failed ++; console.error( 'FAIL loaded chunks beyond horizon:', beyondHorizon ); }
}

console.log( failed ? `\n${ failed } FAILED` : '\nall marine pipeline, triangle & horizon checks passed' );
process.exit( failed ? 1 : 0 );
