// Checks of the water that run without a GPU.
//
//   node tools/water-check.mjs [outDir]
//
// 1. Bakes the water's two textures exactly as the page does (src/isle/water/WaterBake.js) and, given an outDir,
//    writes their channels out as PNGs to look at: the wind sea's slopes (as a normal map), its height and its
//    breaking crests; the caustic net (one look, and the darker of two looks as the shaders read it), the
//    algae mats, their clumps, and the foam lace.
// 2. If the `webgpu` package (Dawn's node bindings) can be found, builds every water shader — both sheets in
//    every Quality tier, a lit material carrying the underwater lighting hooks in each of its modes, the
//    underwater presentation pass and the kelp world's shaders — with the engine's own shader composer and has
//    Tint validate them through Dawn's null backend, as render pipelines.
//    (npm i --no-save webgpu, or set WEBGPU_NODE to the package's path.)
// 3. Draws whole frames through the engine's real renderers (every pipeline, bind group, pass and draw validated).
// 4. The waves, on the processor: sea1's heights and Tidewater's surf heights, the open sea's statistics, the
//    guarantee that no trough uncovers the bed, the surf clock's continuity; storm frames from the beach.
//    Given an outDir, pictures of the surface from above and side-on through the surf.
// 5. If the `wgsl_reflect` package can be found, EXECUTES the wave module's own WGSL in its interpreter, fed the
//    uniform block the page uploads: shader = processor, analytic normals = finite differences, and the swash
//    and its trail on the beach over three waves (nothing pops, nothing appears where no water has been).
//    (npm i --no-save webgpu wgsl_reflect — together: npm prunes what is not saved. WATER_CHECK_QUICK=1 skips 5.)
import { deflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const root = join( dirname( fileURLToPath( import.meta.url ) ), '..' );
const src = ( p ) => pathToFileURL( join( root, 'src/isle', p ) ).href;
const outDir = process.argv[ 2 ] || null;
// ------------------------------------------------------------------------------------------------ PNG
const crcTable = new Uint32Array( 256 ).map( ( _, n ) => { let c = n; for ( let k = 0; k < 8; k ++ ) c = c & 1 ? 0xEDB88320 ^ ( c >>> 1 ) : c >>> 1; return c >>> 0; } );
const crc = ( buf ) => { let c = 0xFFFFFFFF; for ( const b of buf ) c = crcTable[ ( c ^ b ) & 255 ] ^ ( c >>> 8 ); return ( c ^ 0xFFFFFFFF ) >>> 0; };
function png( rgb, w, h ) {
	const raw = Buffer.alloc( ( w * 3 + 1 ) * h );
	for ( let y = 0; y < h; y ++ ) Buffer.from( rgb.buffer, rgb.byteOffset + y * w * 3, w * 3 ).copy( raw, y * ( w * 3 + 1 ) + 1 );
	const chunk = ( type, data ) => {
		const len = Buffer.alloc( 4 ); len.writeUInt32BE( data.length );
		const body = Buffer.concat( [ Buffer.from( type ), data ] );
		const c = Buffer.alloc( 4 ); c.writeUInt32BE( crc( body ) );
		return Buffer.concat( [ len, body, c ] );
	};
	const head = Buffer.alloc( 13 ); head.writeUInt32BE( w, 0 ); head.writeUInt32BE( h, 4 ); head[ 8 ] = 8; head[ 9 ] = 2;
	return Buffer.concat( [ Buffer.from( [ 137, 80, 78, 71, 13, 10, 26, 10 ] ), chunk( 'IHDR', head ), chunk( 'IDAT', deflateSync( raw ) ), chunk( 'IEND', Buffer.alloc( 0 ) ) ] );
}
// ------------------------------------------------------------------------------------------------ 1. the bake
const t0 = performance.now();
const Bake = await import( src( 'water/WaterBake.js' ) );
const N = Bake.BAKE_N;
const wave = Bake.bakeWaveField(), fx = Bake.bakeFxField();
console.log( `bake: ${ ( performance.now() - t0 ).toFixed( 0 ) } ms for both textures (${ N }²)` );
console.log( 'wave:', JSON.stringify( wave.stats ) );
console.log( 'fx:  ', JSON.stringify( fx.stats ) );
let failed = 0;
if ( ! ( wave.stats.clipped < 0.01 ) ) { console.error( 'FAIL: more than 1 % of the baked slopes are clipped' ); failed ++; }
if ( ! ( fx.stats.causticMean > 0.002 ) ) { console.error( 'FAIL: the caustic net is empty' ); failed ++; }
if ( outDir ) {
	mkdirSync( outDir, { recursive: true } );
	// a sheet of panels, each the tile twice over in both directions (so a seam would show)
	const panels = [
		[ 'slopes as a normal map', ( d, q ) => { const sx = d[ q * 4 ] / 127.5 - 1, sy = d[ q * 4 + 1 ] / 127.5 - 1, l = 1 / Math.hypot( sx, sy, 1 ); return [ ( - sx * l * 0.5 + 0.5 ) * 255, ( - sy * l * 0.5 + 0.5 ) * 255, ( l * 0.5 + 0.5 ) * 255 ]; }, wave.data ],
		[ 'height', ( d, q ) => [ d[ q * 4 + 2 ], d[ q * 4 + 2 ], d[ q * 4 + 2 ] ], wave.data ],
		[ 'crests', ( d, q ) => [ d[ q * 4 + 3 ], d[ q * 4 + 3 ], d[ q * 4 + 3 ] ], wave.data ],
		[ 'caustic net', ( d, q ) => { const v = Math.min( 255, ( d[ q * 4 ] / 255 ) ** 2 * Bake.CAUSTIC_MAX * 900 ); return [ v, v, v ]; }, fx.data ],
		[ 'algae mats', ( d, q ) => [ d[ q * 4 + 1 ], d[ q * 4 + 1 ], d[ q * 4 + 1 ] ], fx.data ],
		[ 'clumps', ( d, q ) => [ d[ q * 4 + 2 ], d[ q * 4 + 2 ], d[ q * 4 + 2 ] ], fx.data ],
		[ 'foam lace', ( d, q ) => [ d[ q * 4 + 3 ], d[ q * 4 + 3 ], d[ q * 4 + 3 ] ], fx.data ],
	];
	const S = 2, W = N * S;
	for ( const [ name, fn, data ] of panels ) {
		const img = new Uint8Array( W * W * 3 );
		for ( let y = 0; y < W; y ++ ) for ( let x = 0; x < W; x ++ ) {
			const c = fn( data, ( y % N ) * N + ( x % N ) );
			img.set( c.map( ( v ) => Math.max( 0, Math.min( 255, Math.round( v ) ) ) ), ( y * W + x ) * 3 );
		}
		writeFileSync( join( outDir, name.replace( /\W+/g, '-' ) + '.png' ), png( img, W, W ) );
	}
	// the caustics as the shaders read them: the darker of two looks, at two sizes, drifted — at three moments
	const cau = ( u, v ) => { const x = ( ( Math.floor( u * N ) % N ) + N ) % N, y = ( ( Math.floor( v * N ) % N ) + N ) % N; return ( fx.data[ ( y * N + x ) * 4 ] / 255 ) ** 2 * Bake.CAUSTIC_MAX; };
	const CW = 384, img = new Uint8Array( CW * 3 * CW * 3 );
	for ( let f = 0; f < 3; f ++ ) for ( let y = 0; y < CW; y ++ ) for ( let x = 0; x < CW; x ++ ) {
		const qx = x / CW * 16, qz = y / CW * 16, t = f * 1.5; // 16 m across
		const m = Math.min( cau( qx / 8 + 0.021 * t, qz / 8 + 0.013 * t ), cau( qx * 23 / 256 + 0.31 - 0.017 * t, qz * 23 / 256 + 0.67 + 0.019 * t ) );
		const net = Math.min( m / fx.stats.causticMean, 12 ), lit = 1 + ( net - 1 ) * 0.32;
		// on sand, 2 m down
		const o = ( y * CW * 3 + f * CW + x ) * 3;
		img[ o ] = Math.min( 255, 150 * lit * 0.45 ); img[ o + 1 ] = Math.min( 255, 150 * lit * 0.85 ); img[ o + 2 ] = Math.min( 255, 150 * lit * 0.8 );
	}
	writeFileSync( join( outDir, 'caustics-as-lit.png' ), png( img, CW * 3, CW ) );
	console.log( 'wrote the panels to', outDir );
}
// ------------------------------------------------------------------------------------------------ 2. the shaders
let dawn = null;
for ( const id of [ process.env.WEBGPU_NODE, 'webgpu' ].filter( Boolean ) ) {
	try { dawn = await import( id.startsWith( '/' ) ? pathToFileURL( id ).href : id ); break; } catch ( e ) { /* try the next */ }
}
if ( ! dawn ) {
	console.log( 'shaders: skipped (the `webgpu` package is not installed)' );
	process.exit( failed ? 1 : 0 );
}
Object.assign( globalThis, dawn.globals );
const gpu = dawn.create( [ 'backend=null' ] );
if ( ! gpu.getPreferredCanvasFormat ) gpu.getPreferredCanvasFormat = () => 'bgra8unorm';
Object.defineProperty( globalThis, 'navigator', { value: { gpu }, configurable: true } );
const { GPU } = await import( src( 'engine/gpu/GPU.js' ) );
await GPU.init( { headless: true } );
const device = GPU.device;
const { ShaderModule, UniformBlock, composeShader } = await import( src( 'engine/gpu/Shader.js' ) );
await import( src( 'engine/render/Frame.js' ) ); // registers the frame uniforms every shader sees
const { Texture, RenderTarget } = await import( src( 'engine/gpu/Texture.js' ) );
const { commonModule } = await import( src( 'engine/render/wgsl/common.js' ) );
const { Material } = await import( src( 'engine/render/Material.js' ) );
const { buildMeshShader } = await import( src( 'engine/render/MeshShader.js' ) );
const { Vector3 } = await import( src( 'engine/math/index.js' ) );
const { INLAND_WGSL } = await import( src( 'islands/InlandWater.js' ) );
// the sun's shadow map: the page's is made by SunShadows; a stand-in of the same kind here
const { setShadowMap } = await import( src( 'engine/render/wgsl/lighting.js' ) );
setShadowMap( new Texture( { width: 8, height: 8, depth: 4, dimension: '2d-array', format: 'depth32float', usage: [ 'sample', 'render' ] } ) );
// the terrain's shader module, with small stand-in textures (its WGSL is the real one, read from its source)
const terrainSrc = readFileSync( join( root, 'src/isle/world/TerrainGPU.js' ), 'utf8' );
const TERRAIN_WGSL = /const TERRAIN_WGSL = \/\* wgsl \*\/`([\s\S]*?)`;/.exec( terrainSrc )[ 1 ];
const tex = ( format ) => new Texture( { width: 8, height: 8, format, usage: [ 'sample', 'copyDst' ] } );
const terrainGPU = {
	module: new ShaderModule( {
		name: 'terrain', deps: [ commonModule ],
		uniforms: new UniformBlock( 'TerrainParams', { origin: [ 'f32', - 1024 ], size: [ 'f32', 2048 ], res: [ 'f32', 8 ], shoreRes: [ 'f32', 1 ], sunBake: [ 'vec3f', new Vector3( 0, 1, 0 ) ], sunBaked: [ 'f32', 0 ] }, { label: 'terrainParams' } ),
		bindings: {
			terrainHeightTex: { texture: tex( 'rgba32float' ), sampleType: 'unfilterable-float' },
			terrainNormalTex: { texture: tex( 'rgba8unorm' ) },
			terrainSplatTex: { texture: tex( 'rgba8unorm' ) },
			terrainDetailTex: { texture: tex( 'rgba8unorm' ) },
			terrainShoreTex: { texture: tex( 'rgba32float' ), sampleType: 'unfilterable-float' },
			terrainSunShadowTex: { texture: tex( 'rgba16float' ) },
		},
		code: TERRAIN_WGSL + INLAND_WGSL,
	} ),
};
const clouds = { module: new ShaderModule( { name: 'clouds', deps: [ commonModule ], code: 'fn cloudsShadow( worldXZ: vec2f ) -> f32 { return 1.0; }\n' } ) };
const sceneRenderer = {
	opaqueCopy: new RenderTarget( 4, 4, { colors: [ 'rgba16float' ], depth: 'depth32float', label: 'opaqueCopy' } ),
	hullMaskRT: new RenderTarget( 4, 4, { colors: [ 'r16float' ], depth: 'depth32float', label: 'hullMask' } ),
	hullMaskActive: { value: 0 },
};
sceneRenderer.sceneRT = sceneRenderer.opaqueCopy;
// compile one shader as a render pipeline; report what Tint says
async function check( label, code, { targets, buffers = [], depth = true } ) {
	device.pushErrorScope( 'validation' );
	const module = device.createShaderModule( { code } );
	const info = await module.getCompilationInfo();
	const errors = info.messages.filter( ( m ) => m.type === 'error' );
	let pipeErr = null;
	if ( ! errors.length ) {
		const desc = { layout: 'auto', vertex: { module, entryPoint: 'vs', buffers }, fragment: { module, entryPoint: 'fs', targets: targets.map( ( format ) => ( { format } ) ) }, primitive: { topology: 'triangle-list' } };
		if ( depth ) desc.depthStencil = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' };
		try { await device.createRenderPipelineAsync( desc ); } catch ( e ) { pipeErr = e.message; }
	}
	const scope = await device.popErrorScope();
	if ( errors.length || pipeErr || scope ) {
		failed ++;
		console.error( `FAIL ${ label }` );
		for ( const m of errors.slice( 0, 6 ) ) console.error( `   ${ m.lineNum }:${ m.linePos } ${ m.message }\n      | ${ ( code.split( '\n' )[ m.lineNum - 1 ] || '' ).trim().slice( 0, 180 ) }` );
		if ( pipeErr ) console.error( '   pipeline: ' + pipeErr.slice( 0, 600 ) );
		else if ( scope && ! errors.length ) console.error( '   ' + scope.message.slice( 0, 600 ) );
	} else console.log( `ok   ${ label }  (${ code.length } chars${ info.messages.length ? ', ' + info.messages.length + ' notes' : '' })` );
}
const MAIN = [ 'rgba16float' ];
const POS = [ { name: 'position', wgsl: 'vec3f', location: 0, instanced: false } ];
const POS_BUF = [ { arrayStride: 12, attributes: [ { shaderLocation: 0, offset: 0, format: 'float32x3' } ] } ];
const meshShader = ( material, pass ) => {
	const s = buildMeshShader( material, POS, pass );
	return composeShader( { modules: s.modules, bindings: s.bindings, code: s.code, defines: s.defines, stage: 'render', label: material.name } ).code;
};
// the lighting hooks first: every material built after this carries them, as in the page
const { installWaterLight } = await import( src( 'water/WaterLight.js' ) );
installWaterLight( { terrainGPU, clouds } );
const { createWaterShared, createSheetMaterial, WATER_TIERS } = await import( src( 'water/SheetMaterial.js' ) );
for ( const quality of Object.keys( WATER_TIERS ) ) {
	const shared = createWaterShared( { terrainGPU, sceneRenderer, clouds, quality } );
	for ( const fresh of [ false, true ] ) {
		await check( `${ fresh ? 'fresh' : 'sea' } sheet, ${ quality }`, meshShader( createSheetMaterial( { shared, fresh } ), { kind: 'main', late: true } ), { targets: MAIN, buffers: POS_BUF } );
	}
}
for ( const mode of [ 'full', 'lite', 'none' ] ) {
	await check( `lit material under the water light, ${ mode }`, meshShader( new Material( { name: 'lit-' + mode, underwaterLighting: mode } ), { kind: 'main' } ), { targets: MAIN, buffers: POS_BUF } );
}
await check( 'blended material in the murk', meshShader( new Material( { name: 'glass', transparent: true } ), { kind: 'main', late: true } ), { targets: MAIN, buffers: POS_BUF } );
// the presentation pass: built (and validated as a pipeline) by the engine's own FullscreenPass
{
	device.pushErrorScope( 'validation' );
	let err = null;
	try {
		const { UnderwaterPresent } = await import( src( 'water/UnderwaterPresent.js' ) );
		const present = new UnderwaterPresent( { sceneRenderer } );
		const info = await device.createShaderModule( { code: present.pass.source } ).getCompilationInfo();
		const e = info.messages.find( ( m ) => m.type === 'error' );
		if ( e ) err = `${ e.lineNum }:${ e.linePos } ${ e.message } | ${ ( present.pass.source.split( '\n' )[ e.lineNum - 1 ] || '' ).trim() }`;
		await GPU.pipelinesReady();
	} catch ( e ) { err = e.message; }
	const scope = await device.popErrorScope();
	if ( err || scope ) { failed ++; console.error( 'FAIL underwater presentation: ' + ( err || scope.message ).slice( 0, 700 ) ); } else console.log( 'ok   underwater presentation' );
}
// the kelp world's own shaders (High / Balanced / Light+NOSH, including vsImp/fsImp cross-plane imposters)
try {
	const { createSeakelpShaders } = await import( src( 'marine/SeakelpShaders.js' ) );
	let n = 0, bad = 0;
	for ( const [ LV, SHADOW, SHADOWS ] of [ [ 0, 2048, true ], [ 1, 1024, true ], [ 2, 0, false ] ] ) {
		for ( const [ name, value ] of Object.entries( createSeakelpShaders( { LV, SHADOW, SHADOWS } ) ) ) {
			if ( typeof value !== 'string' ) continue;
			n ++;
			const info = await device.createShaderModule( { code: value } ).getCompilationInfo();
			const e = info.messages.find( ( m ) => m.type === 'error' );
			if ( e ) { bad ++; failed ++; console.error( `FAIL kelp shader ${ name } (LV ${ LV }): ${ e.lineNum }:${ e.linePos } ${ e.message } | ${ ( value.split( '\n' )[ e.lineNum - 1 ] || '' ).trim().slice( 0, 160 ) }` ); }
		}
	}
	if ( ! bad ) console.log( `ok   kelp world: ${ n } shader modules (High / Balanced / Light+NOSH)` );
} catch ( e ) { failed ++; console.error( 'FAIL kelp world shaders: ' + e.message.slice( 0, 300 ) ); }
// ------------------------------------------------------------------------------------------------ 3. whole frames
// The water drawn by the engine's own renderers over a small made-up island (a lake, a river and a marsh on it),
// from the air and from under the sea: every pipeline, bind group, pass and draw validated by Dawn.
try {
	const { MeshRenderer } = await import( src( 'engine/render/MeshRenderer.js' ) );
	const { SceneRenderer } = await import( src( 'engine/render/SceneRenderer.js' ) );
	const { PerspectiveCamera } = await import( src( 'engine/scene/Camera.js' ) );
	const { Scene } = await import( src( 'engine/scene/Scene.js' ) );
	const { Mesh } = await import( src( 'engine/scene/Mesh.js' ) );
	const { BufferGeometry, Float32BufferAttribute } = await import( src( 'engine/geometry/index.js' ) );
	const { setFrameCamera, G } = await import( src( 'engine/render/Frame.js' ) );
	const { packHeightsInland } = await import( src( 'islands/InlandWater.js' ) );
	const { WaterSheets } = await import( src( 'water/WaterSheets.js' ) );
	const { SheetQuery } = await import( src( 'water/WaterQuery.js' ) );
	const { UnderwaterPresent } = await import( src( 'water/UnderwaterPresent.js' ) );
	// the terrain window: a cone of an island, 2 km across
	const res = 128, size = 2048, texel = size / res, origin = - size / 2;
	const heights = new Float32Array( res * res ), fBody = new Uint8Array( res * res ), fLevel = new Float32Array( res * res );
	for ( let j = 0; j < res; j ++ ) for ( let i = 0; i < res; i ++ ) {
		const x = origin + ( i + 0.5 ) * texel, z = origin + ( j + 0.5 ) * texel, r = Math.hypot( x, z ), q = j * res + i;
		let h = 18 - r * 0.05, body = 0;
		if ( Math.hypot( x - 120, z ) < 70 ) { h = - 3; body = 2; } // a lake
		else if ( Math.abs( x + 60 ) < 14 && z > - 300 && z < 300 ) { h = - 1.5; body = 3; } // a river
		else if ( Math.hypot( x, z - 220 ) < 60 ) { h = - 0.8; body = 5; } // a marsh
		else if ( h < 0 ) body = 1;
		heights[ q ] = h;
		fBody[ q ] = body;
	}
	const data = {
		res, size, texel, origin, heights, fBody, fLevel, offsetX: 123456, offsetZ: - 7777,
		heightAt( x, z ) {
			const i = Math.min( res - 1, Math.max( 0, Math.floor( ( x - origin ) / texel ) ) ), j = Math.min( res - 1, Math.max( 0, Math.floor( ( z - origin ) / texel ) ) );
			return heights[ j * res + i ];
		},
	};
	packHeightsInland( data );
	const W = 96, H = 64;
	const renderer = new MeshRenderer();
	const scene = new Scene();
	const camera = new PerspectiveCamera( 62, W / H, 0.1, 20000 );
	const real = new SceneRenderer( renderer, scene, camera );
	real.setSize( W, H );
	// something opaque standing in the water (lit: it carries the underwater lighting hooks), also the hull that is masked
	const tri = new BufferGeometry();
	tri.setAttribute( 'position', new Float32BufferAttribute( [ - 5, - 4, 0, 5, - 4, 0, 0, 6, 0, - 5, - 4, 3, 5, - 4, 3, 0, 6, 3 ], 3 ) );
	tri.setAttribute( 'normal', new Float32BufferAttribute( [ 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1 ], 3 ) );
	tri.setIndex( [ 0, 1, 2, 3, 5, 4 ] );
	tri.computeBoundingSphere();
	const post = new Mesh( tri, new Material( { name: 'post' } ) );
	post.position.set( 0, 0, 660 );
	scene.add( post );
	real.addHullMask( tri, post );
	const water = new WaterSheets( { scene, data, terrainGPU, camera, sceneRenderer: real, clouds, quality: 'high' } );
	const query = new SheetQuery( water );
	const slot = query.allocate( 'boatHull', 24 );
	const present = new UnderwaterPresent( { sceneRenderer: real } );
	const out = new Texture( { width: W, height: H, format: gpu.getPreferredCanvasFormat(), usage: [ 'render' ] } );
	const st = water.stats();
	console.log( `sheets: ${ st.drawCalls } draw calls, sea ${ st.seaTriangles } triangles, ${ st.freshBodies } fresh bodies in ${ st.freshTriangles } triangles` );
	if ( st.freshBodies !== 3 ) { failed ++; console.error( 'FAIL: expected the lake, the river and the marsh as 3 bodies, found ' + st.freshBodies ); }
	const views = [ [ 'from the air, over the sea', 0, 4, 700 ], [ 'from the air, over the lake', 120, 3, 30 ], [ 'under the sea', 0, - 3, 700 ], [ 'under the lake', 120, - 1.5, 0 ], [ 'from the air again', 0, 4, 700 ] ];
	for ( const [ name, x, y, z ] of views ) {
		device.pushErrorScope( 'validation' );
		let thrown = null, eye = null;
		try {
			GPU.beginFrame();
			G.time.value += 1 / 60;
			camera.position.set( x, y, z );
			camera.updateMatrixWorld();
			eye = water.update( 1 / 60, camera );
			query.setCamera( x, z );
			for ( let i = 0; i < 24; i ++ ) query.setPoint( slot + i, x + i * 0.7, z - i * 0.4 );
			query.update();
			G.cameraUnderwater.value = eye.under ? 1 : 0;
			G.cameraWaterHeight.value = eye.surface;
			setFrameCamera( camera, W, H );
			real.render();
			present.update( 1 / 60, eye, camera, W, H );
			present.render( out.view() );
			GPU.submit();
			await GPU.pipelinesReady();
			await device.queue.onSubmittedWorkDone();
		} catch ( e ) { thrown = e; }
		const scope = await device.popErrorScope();
		const wantUnder = y < 0;
		const bad = thrown || scope || ! eye || eye.under !== wantUnder || ! query.cpu.subarray( 0, query.count * 4 ).every( Number.isFinite );
		if ( bad ) {
			failed ++;
			console.error( `FAIL frame ${ name }: ${ thrown ? thrown.stack.split( '\n' ).slice( 0, 4 ).join( ' | ' ) : scope ? scope.message.slice( 0, 900 ) : 'eye ' + JSON.stringify( eye ) }` );
		} else console.log( `ok   frame ${ name }  (eye ${ eye.under ? 'under, ' + eye.depth.toFixed( 2 ) + ' m down' : 'above' }, fresh ${ eye.w.toFixed( 2 ) }, surface ${ eye.surface.toFixed( 3 ) }, ${ renderer.stats ? renderer.stats.draws : '?' } draws)` );
	}
	// the floating origin: moving it by its 256 m steps leaves the surface where it was (to a tenth of a millimetre)
	const before = water.surfaceAt( 300, 650, {} ).height;
	data.offsetX += 256 * 7; data.offsetZ -= 256 * 3;
	water._advance( 0 );
	const after = water.surfaceAt( 300 - 256 * 7, 650 + 256 * 3, {} );
	// (the made-up island does not move with the origin, so compare the swell alone: same depth class out at sea)
	const swell = ( xx, zz ) => water.swell.reduce( ( a, t ) => a + t.amp * Math.sin( xx * t.kx + zz * t.kz + t.phase ), 0 );
	data.offsetX -= 256 * 7; data.offsetZ += 256 * 3;
	water._advance( 0 );
	const s0 = swell( 300, 650 );
	data.offsetX += 256 * 7; data.offsetZ -= 256 * 3;
	water._advance( 0 );
	const s1 = swell( 300 - 256 * 7, 650 + 256 * 3 );
	if ( Math.abs( s0 - s1 ) > 1e-4 || ! Number.isFinite( before ) || ! Number.isFinite( after.height ) ) { failed ++; console.error( `FAIL: the swell jumps when the origin moves (${ s0 } -> ${ s1 })` ); }
	else console.log( `ok   the swell is the same across a floating-origin shift (${ s0.toFixed( 5 ) } m both sides; amplitude ${ water.swellAmp.toFixed( 2 ) } m)` );
	water.rebuild();
	// -------------------------------------------------------------------------------------------- 4. the waves
	// The open sea (sea1's storm sea as Gerstner trains), the surf (Tidewater's shore waves) and their blend.
	const Sea = await import( src( 'water/SeaState.js' ) );
	const { computeShoreField } = await import( src( 'world/ShoreField.js' ) );
	const check = ( ok, msg ) => { if ( ok ) console.log( 'ok   ' + msg ); else { failed ++; console.error( 'FAIL ' + msg ); } };
	// sea1's heights: its own Hs estimate, and the trains carry exactly that energy
	const energyHs = ( st, h ) => 4 * Math.sqrt( Sea.seaAmplitudes( st, h ).reduce( ( a, v ) => a + v * v / 2, 0 ) );
	const hs0 = Sea.seaHs( 0, 1 ), hs1 = Sea.seaHs( 1, 1 );
	check( Math.abs( hs0 - 3.47 ) < 0.06 && Math.abs( hs1 - 8.55 ) < 0.1 && Math.abs( energyHs( 0, 1 ) - hs0 ) < 1e-9 && Math.abs( energyHs( 1, 2.5 ) - Sea.seaHs( 1, 2.5 ) ) < 1e-9,
		`sea1's open sea: Hs ${ hs0.toFixed( 2 ) } m clear, ${ Sea.seaHs( 0.5, 1 ).toFixed( 2 ) } m rough, ${ hs1.toFixed( 2 ) } m storm (x0.2: ${ Sea.seaHs( 0, 0.2 ).toFixed( 2 ) } m, storm x2.5: ${ Sea.seaHs( 1, 2.5 ).toFixed( 1 ) } m); ${ Sea.SEA_N } trains carry exactly that` );
	check( Math.abs( Sea.shoreAmplitude( 0, 1 ) - 0.34 ) < 1e-9 && Math.abs( Sea.shoreAmplitude( 0.5, 1 ) - 0.56 ) < 1e-9 && Math.abs( Sea.shoreAmplitude( 1, 1 ) - 0.9 ) < 1e-9 && Sea.shoreAmplitude( 1, 2.5 ) === 1.4,
		`Tidewater's surf: amplitude 0.34 / 0.56 / 0.90 m at storm 0 / 50 / 100 % (breakers ${ [ 0, 0.5, 1 ].map( ( q ) => Sea.breakerHeight( Sea.shoreAmplitude( q, 1 ) ).toFixed( 2 ) ).join( ' / ' ) } m), never over 1.4 m` );
	// the surf's travel-time field over the made-up island, as the page builds it
	const field = Sea.prepareShoreField( computeShoreField( data, { res: 256, swellDir: [ 0, - 1 ] } ) );
	let badT = 0;
	for ( let k = 0; k < field.res * field.res; k ++ ) if ( field.data[ k * 4 ] >= Sea.SHORE_INVALID && Math.hypot( field.data[ k * 4 + 1 ], field.data[ k * 4 + 2 ] ) > 1e-6 ) badT ++;
	check( badT === 0 && field.tMax > field.tMin, `shore field: arrival times ${ field.tMin.toFixed( 0 ) } .. ${ field.tMax.toFixed( 0 ) } s; no exposed cell without one` );
	if ( terrainGPU.setShoreField ) terrainGPU.setShoreField( field ); // (the stand-in terrain here keeps its 1-texel field: Dawn validates, it does not rasterise)
	water.setShoreField( field );
	const setSea = ( st, h ) => {
		water.seaState.storm.value = st; water.seaState.height.value = h;
		water.seaState.choppiness.value = 0.9 + 1.1 * st;
		water.shoreState.amplitude.value = Sea.shoreAmplitude( st, h );
		water.shoreState.period.value = Sea.stormCurve( Sea.SHORE.period, st );
		water._advance( 0 );
	};
	// the open sea's statistics: 4 sigma of the surface far from land IS Hs
	const deepStats = () => {
		let n = 0, m1 = 0, m2 = 0, top = - 1e9, bot = 1e9; const o = {};
		for ( let t = 0; t < 400; t ++ ) {
			water._advance( 0.73 );
			for ( let q = 0; q < 24; q ++ ) { const h = water._seaAt( q * 173.3, q * 91.7 - t * 13.1, 500, o ).h; n ++; m1 += h; m2 += h * h; top = Math.max( top, h ); bot = Math.min( bot, h ); }
		}
		return { hs: 4 * Math.sqrt( m2 / n - ( m1 / n ) ** 2 ), top, bot };
	};
	setSea( 0, 1 );
	const d0 = deepStats();
	setSea( 1, 1 );
	const d1 = deepStats();
	check( Math.abs( d0.hs / hs0 - 1 ) < 0.12 && Math.abs( d1.hs / hs1 - 1 ) < 0.12,
		`open sea, measured on the processor's copy: Hs ${ d0.hs.toFixed( 2 ) } m clear (crests +${ d0.top.toFixed( 1 ) } / troughs ${ d0.bot.toFixed( 1 ) } m), ${ d1.hs.toFixed( 2 ) } m storm (+${ d1.top.toFixed( 1 ) } / ${ d1.bot.toFixed( 1 ) } m), chop ${ water.seaChop.toFixed( 2 ) }` );
	// THE guarantee: in the worst sea the bars allow, no trough uncovers the bed — anywhere from the deep to the sand
	const transect = ( st, h ) => {
		setSea( st, h );
		let worst = 1e9, where = 0, film = 1e9, surfTop = - 1e9, surfBot = 1e9, n = 0; const o = {};
		for ( let t = 0; t < 160; t ++ ) {
			water._advance( 0.31 );
			for ( let a = 0; a < 6; a ++ ) for ( let r = 361; r < 1010; r += r < 420 ? 0.9 : 6.3 ) {
				const x = Math.cos( a * 1.07 + 0.2 ) * r, z = Math.sin( a * 1.07 + 0.2 ) * r, sf = water.surfaceAt( x, z, o );
				if ( ! Number.isFinite( sf.height ) ) { n = - 1e9; continue; }
				n ++;
				const col = sf.height - ( sf.level - sf.depth );
				if ( sf.depth > 0 && col < film ) film = col;
				if ( sf.depth >= 1.6 ) { const left = col / sf.depth; if ( left < worst ) { worst = left; where = sf.depth; } }
				if ( sf.depth > 1 && sf.depth < 5 ) { surfTop = Math.max( surfTop, sf.height ); surfBot = Math.min( surfBot, sf.height ); }
			}
		}
		return { worst, where, film, surfTop, surfBot, n };
	};
	for ( const [ st, h, name ] of [ [ 0, 1, 'clear x1' ], [ 1, 1, 'storm x1' ], [ 1, 2.5, 'storm x2.5' ] ] ) {
		const tr = transect( st, h );
		check( tr.n > 0 && tr.worst >= 0.199 && tr.film > 0.025, `${ name }: the bed is never uncovered — the deepest trough leaves ${ ( tr.worst * 100 ).toFixed( 0 ) } % of the water (over ${ tr.where.toFixed( 1 ) } m), the thinnest film on the beach face is ${ ( tr.film * 100 ).toFixed( 1 ) } cm; surf zone crests +${ tr.surfTop.toFixed( 2 ) } m, troughs ${ tr.surfBot.toFixed( 2 ) } m` );
	}
	// the surf's clock: a change of period and a refilled field leave the wave at the eye's shore where it was
	setSea( 0.3, 1 );
	camera.position.set( 0, 3, 372 );
	camera.updateMatrixWorld();
	water.update( 1 / 60, camera );
	const sAt = () => water._phi - water._shoreT0 / water._shoreP;
	const sA = sAt();
	water.shoreState.period.value = 12.5;
	water._advance( 0 );
	const sB = sAt();
	const shifted = { ...field, data: Float32Array.from( field.data, ( v, i ) => ( i % 4 === 0 || i % 4 === 3 ) && v < Sea.SHORE_INVALID ? v + 123.4 : v ) };
	water.setShoreField( shifted );
	const sC = sAt();
	const wrapped = ( a, b ) => { const d = ( ( a - b ) % Sea.SHORE.wrap + Sea.SHORE.wrap ) % Sea.SHORE.wrap; return Math.min( d, Sea.SHORE.wrap - d ); };
	check( water._shoreT0 > 0 && wrapped( sA, sB ) < 1e-6 && wrapped( sB, sC ) < 1e-6, `the surf's clock holds the wave at the eye's shore through a period change and a refilled field (phase ${ sA.toFixed( 4 ) })` );
	water.setShoreField( field );
	// a storm, from the beach: the stand-in sheet, the swash and the trail, through the real renderers
	setSea( 1, 1.6 );
