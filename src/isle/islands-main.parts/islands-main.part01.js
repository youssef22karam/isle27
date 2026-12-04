// Tidewater Islands — tidewater's sea, boat, shoreline waves, sky, sun and
// lighting over island29's infinite procedural archipelago (single-file
// build, all WebGPU).
//
// What is tidewater's, unmodified (construction and per-frame order follow
// the game's own App.js): the engine, Sky / Atmosphere / Environment +
// SunShadows lighting, the BoatModel + BoatController, and the Player
// walker/captain.
//
// The water (water/): isle23's sea, lakes, rivers and wetlands — their surfaces, the light under them and the
// view from inside them — rebuilt to cost next to nothing. isle23's machinery stays out: no OceanFFT, no
// WaterSurface / WaterMaterial, no ShoreWaves / ShoreSim / SurfFoam / Breakers / Spray, no Caustics or SeaDetail
// compute passes, no refraction pass, no screen-space reflection march, no GPU WaterQuery read-back, no
// ray-marched underwater view. In their place:
//   WaterBake.js         two 256² textures baked ONCE at load on the processor: a wind sea's slopes, height and
//                        breaking crests; and a caustic net, swamp-algae mats, clumps and foam lace
//   WaterSheets.js       two draw calls (the sea's sheet round the eye; every lake, river and marsh merged),
//                        whose whole motion is a few numbers a frame into one uniform block
//   SheetMaterial.js     isle23's water shading (Fresnel, sky / sun / land reflection, the bed seen through
//                        each water's own optics, in-scatter, foam, blackwater and algae, Snell's window)
//                        from those textures and the frame's existing opaque copy
//   WaterLight.js        the water column's tint and the caustic net on everything under water (lighting hooks)
//   WaterQuery.js        the swimmer's and the boat's water, from the same three sines on the processor
//   UnderwaterPresent.js the frame's last pass: shafts of sun, waver and mask when the eye is under
// The HUD's sea-state panel drives it through the same shapes it drove isle23's FFT and shore objects
// (water.seaState / water.shoreState). ?dry in the URL keeps the physics dry (DryQuery below): the walker and
// the boat then keep to the ground under the drawn water.
//
// What is island29's: the infinite archipelago — 8,000 m cells, ~72% with
// an island, generated/streamed as you move, no boundary — and the island
// terrains themselves: islands/IslandGen.js drives island29's own terrain
// generator (the verbatim worker modules under islands/gen/), so the
// islands come with their full geo terrain — archetypes, erosion, the
// river/lake/marsh hydrology network and the geology sculpt included.
//
// What is mine (glue): islands/ArchipelagoData.js (the archipelago behind
// tidewater's TerrainData interface, with a floating origin so the world
// is endless inside a fixed 2048 m terrain domain), islands/Hud.js
// (island29's control scheme driving tidewater's Player), and this file.
//
// Excluded by the recipe: tidewater's own kelp/underwater systems,
// trees/grass/vegetation, its village/pier/props/fishing game, PostFX and
// the refraction pass (as in the earlier tidewater-sea build).
//
// Fresh water's growth, without the water (freshwater/): the kelp forest
// that used to be a separate three.js dive screen grows in the island
// itself now. Kelp, ribbon weed, lilies and reeds stand on the beds of the
// lakes, rivers and wetlands, on beds with their own ground. The water's
// own view of itself (UnderwaterView, Motes, Shoal, FreshLight) went with
// the sea; the frame's present pass is islands-main's own plain tonemap.
//
// Sun, day/night cycle, clouds and weather (added 2026-11-27): the sun
// already followed the game's own settings/updateSun path; the cycle now
// runs (timeSpeed > 0) and tidewater's volumetric clouds (sky/Clouds.js,
// unmodified) are wired in the game's own order and handed to every
// consumer the game hands them to. The HUD's menu carries the controls —
// sun/time, cloud cover + cirrus, and the sea-state presets + sliders
// from the game's own panel (ui/AppUI.js) — bound through
// islands/EnvControls.js, which writes to the same live objects.

import './islands/park-reef.js'; // FIRST: parks WORLD.reef before Terrain.js bakes it (see the file)
import { Engine } from './engine/Engine.js';
import { Vector3, Color, MathUtils } from './engine/index.js';
import { GPU, FrameUniforms, setFrameCamera, FullscreenPass } from './engine/webgpu.js';
import { G } from './core/Globals.js';
import { SceneRenderer, LAYERS } from './core/SceneRenderer.js';
import { Input } from './core/Input.js';
import { Atmosphere, SUN_ILLUMINANCE } from './sky/Atmosphere.js';
import { Sky, sunDirectionFromTime } from './sky/Sky.js';
import { Clouds } from './sky/Clouds.js';
import { Environment } from './sky/Environment.js';
import { SunShadows } from './engine/webgpu.js';
import { AirMotes } from './fx/AirMotes.js';
import { computeShoreField } from './world/ShoreField.js'; import { prepareShoreField } from './water/SeaState.js';
import { TerrainGPU } from './world/TerrainGPU.js';
import { Terrain } from './world/Terrain.js';
import { HorizonTerrain } from './world/HorizonTerrain.js';
import { Colliders } from './world/Colliders.js';
import { BoatModel } from './world/BoatModel.js';
import { WORLD } from './world/WorldLayout.js';
import { Player } from './player/Player.js';
import { BoatController } from './player/BoatController.js';
import { installGroundBounce } from './materials/GroundBounce.js';
import { bakeTerrainMaps, buildShadowHeights } from './world/terrain/TerrainBake.js';
import { generateMipmaps } from './engine/gpu/Mipmaps.js';
import { ArchipelagoData } from './islands/ArchipelagoData.js';
import { islandDescriptor, WORLD_SEED } from './islands/IslandGen.js';
import { InputFacade, LookCam, Hud } from './islands/Hud.js';
import { createEnvControls } from './islands/EnvControls.js';
import { packHeightsInland } from './islands/InlandWater.js';
import { installExplore } from './islands/Explore.js';
import { Freshwater, createFreshBed } from './freshwater/Freshwater.js'; import { WaterSheets } from './water/WaterSheets.js'; import { KELP_RADIUS } from './marine/SeakelpMath.js';
import { SheetQuery } from './water/WaterQuery.js'; import { installWaterLight } from './water/WaterLight.js'; import { UnderwaterPresent } from './water/UnderwaterPresent.js';
import { IslandFlora } from './vegetation/IslandFlora.js';
import { GrassCover } from './vegetation/GrassCover.js';
import { Marine } from './marine/Marine.js';
import { QUALITY_PROFILES, resolveQuality, saveQuality, needsRebuild } from './islands/Quality.js';

const _up = new Vector3( 0, 1, 0 );
const SHIFT_AT = 820; // shift the floating origin when the player strays this far (m) from local origin
const SHIFT_STEP = 256; // shifts are multiples of this, bringing the player back near the origin

// ------------------------------------------------------------ the dry stub (?dry)
// With ?dry in the URL the physics has no water (the water is still drawn).
//
// DryQuery — the WaterQuery CPU interface (the player's swim checks, the
// boat's hull samples, the camera water height) with the one answer a dry
// world gives: the water surface is 10 km below everything, forever. The
// player never swims, the camera is never under water, and the boat's
// integrator gets no buoyancy — its own terrain grounding settles the
// hull on the ground instead.
const DRY_WATER_H = - 10000;
class DryQuery {

	constructor() {

		this.inputs = new Float32Array( 64 * 4 );
		this.cpu = new Float32Array( 64 * 4 );
		this.resultInputs = new Float32Array( 64 * 4 );
		for ( let i = 0; i < 64; i ++ ) this.cpu[ i * 4 ] = DRY_WATER_H;
		this.cpuValid = false;
		this.version = 0;
		this.resultTime = 0;
		this.latency = 0.05; // s (BoatController asks where its samples will be by then)
		this.count = 1; // slot 0 is the camera, as in WaterQuery
		this.slots = new Map();

	}

	setCamera( x, z ) {

		this.inputs[ 0 ] = x;
		this.inputs[ 1 ] = z;

	}

	// allocate named slots (e.g. 'boat' -> 24 points). Returns the first index.
	allocate( name, n ) {

		if ( this.slots.has( name ) ) return this.slots.get( name ).start;
		const start = this.count;
		if ( start + n > 64 ) throw new Error( 'DryQuery: out of slots' );
		this.slots.set( name, { start, n } );
		this.count += n;
		return start;

	}

	setPoint( i, x, z ) {

		this.inputs[ i * 4 ] = x;
		this.inputs[ i * 4 + 1 ] = z;

	}

	// last results: { height, nx, nz, floor } — always the dry answer
	get( i, out = {} ) {

		out.height = DRY_WATER_H;
		out.nx = 0;
		out.nz = 0;
		out.floor = 0;
		return out;

	}

	update() {

		this.resultInputs.set( this.inputs );
		this.cpuValid = true;
		this.version ++;
		this.resultTime = G.time.value;

	}

	// WGSL camera water state — only the (removed) water material read it;
	// kept so any stray consumer still gets the dry answer.
	cameraState() {

		const mk = ( e ) => {

			const o = new String( e ); // eslint-disable-line no-new-wrappers
			o.module = null;
			return o;

		};
		const r = mk( 'vec4f( -10000.0, 0.0, 0.0, 0.0 )' );
		for ( const c of 'xyzw' ) r[ c ] = mk( '-10000.0' );
		return r;

	}

}

class IslandsApp {

	constructor( container ) {

		this.container = container;
		this.settings = { timeOfDay: 15.8, sunAzimuth: 0, timeSpeed: 0, exposure: 0.68, renderScale: 1 };
		this.camWaterH = 0;
		this.qualityName = resolveQuality();
		this.profile = QUALITY_PROFILES[ this.qualityName ];
		this.mode = 'walk'; // UI mode: 'look' | 'walk' | 'boat' (boat ⇔ player is at the helm)
		this.shifting = false;
		this._shiftCheckT = 0;
		this.horizons = new Map();
		this._fpsFrames = 0;
		this._fpsLastT = 0;
		this.marine = null;

	}

	setQuality( name ) {

		if ( ! QUALITY_PROFILES[ name ] || name === this.qualityName ) return;
		saveQuality( name );
		const target = QUALITY_PROFILES[ name ];
		const rebuild = needsRebuild( this.profile, target );
		this.qualityName = name;
		this.profile = target;
		if ( this.engine ) {

			this.engine.targetHeight = target.height;
			this.engine.resize();
			this.settings.renderScale = this.engine.renderScale;

		}
		if ( this.clouds ) this.clouds.resolutionScale = this.settings.renderScale;
		if ( this.shadows ) this.shadows.enabled = target.shadows;
		if ( this.hud ) this.hud.setQualityUI( name, rebuild ? 'Applying — reloading…' : target.height + 'p' );
		if ( rebuild ) setTimeout( () => window.location.reload(), 450 );

	}

	// ------------------------------------------------------------ modes (island29's buttons)
	setMode( mode ) {

		const p = this.player;
		if ( mode === 'look' ) {

			this.mode = 'look';
			this.lookCam.init = false;
			return;

		}
		if ( mode === 'walk' ) {

			this.mode = 'walk';
			if ( p.mode === 'boat' ) { p.leaveHelm(); p.exitBoat(); }
			else if ( p.mode === 'deck' ) p.exitBoat();
			return;

		}
		if ( mode === 'boat' ) {

			this.mode = 'boat';
			if ( p.mode === 'walk' || p.mode === 'swim' ) p.enterBoat();
			else if ( p.mode === 'deck' ) p.takeHelm();

		}

	}

	async init( progress = () => {} ) {

		const profile = this.profile;
		const engine = this.engine = new Engine( this.container );
		await engine.init();
		engine.targetHeight = profile.height; // Light 720 / Balanced 1080 / High 1440
		engine.resize();
		this.settings.renderScale = engine.renderScale;
		const { scene, camera } = engine;
		this.scene = scene;
		this.camera = camera;
		camera.near = 0.1;
		camera.updateProjectionMatrix();
		const renderer = engine.meshRenderer;
		this.renderer = renderer;

		progress( 'Sky…' );
		const atmosphere = this.atmosphere = new Atmosphere( renderer );
		const sky = this.sky = new Sky( atmosphere );
		// clouds, in the game's own order (App.js): constructed with the
		// sky, then handed to it before anything builds a shader. This is
		// tidewater's volumetric cloud system (sky/Clouds.js, unmodified) —
		// the game's ?oldClouds configuration. Its current default
		// (sky/SkyProClouds.js) fetches two external noise blobs
		// (public/clouds/*.bin, ~900 KB) over HTTP at runtime, which this
		// single-file build cannot serve; Clouds.js is fully procedural.
		const clouds = this.clouds = new Clouds( renderer, atmosphere );
		sky.clouds = clouds;
		clouds.coverage.value = 0.28;
		clouds.cirrus.value = 0.42;
		clouds.viewSteps.value = this.qualityName === 'light' ? 5 : this.qualityName === 'balanced' ? 8 : 10;
		clouds.resolutionScale = engine.renderScale; // App.js ties it to the render scale
		const shadows = this.shadows = new SunShadows( { size: profile.shadowSize, splits: [ 10, 60, 400 ], lightMargin: 200, normalBias: [ 0.015, 0.06, 0.3 ], bias: 0.00002 } );
		shadows.enabled = profile.shadows;
		shadows.layerMask = ( 1 << LAYERS.OPAQUE ) | ( 1 << LAYERS.TRANSPARENT );
		this.environment = new Environment( renderer, scene, sky );
		this.environment.interval = this.qualityName === 'light' ? 10 : 4;

		// ---- the archipelago: generate the home island, find its spawn
		// beach, then put the floating-origin window ON that beach (local
		// (0, -45)) — the window starts where the player starts, and the
		// beach lands inside tidewater's breaker-station transect, which by
		// the game's own design scans the shore near the domain centre.
		progress( 'Raising the home island…' );
		await nextFrame();
		// the world seed: island29's app default (App.tsx runs seed 504 and
		// honours ?seed= the same way). The provider and the descriptor must
		// agree on it — a mismatch silently generates a different archipelago.
		const worldSeed = Number( new URLSearchParams( location.search ).get( 'seed' ) ) || WORLD_SEED;
		const data = this.data = new ArchipelagoData( 2048, 1024, worldSeed );
		const homeDesc = islandDescriptor( 0, 0, worldSeed );
		// the full island29 generator runs in seconds per island; pump it
		// asynchronously so the loader paints kn's own stage labels
		await data.generateIslandAsync( homeDesc, ( p ) => { if ( p.label ) progress( p.label + '…' ); } );
		const spawn = data.findSpawn( homeDesc );
		if ( ! spawn ) throw new Error( 'No beach found on the home island (seed ' + worldSeed + ')' );
		const beachV = { x: homeDesc.cx + spawn.beach.x, z: homeDesc.cz + spawn.beach.z }; // virtual coords
		const boatV = { x: homeDesc.cx + spawn.boat.x, z: homeDesc.cz + spawn.boat.z };
		data.setOffset( Math.round( beachV.x ), Math.round( beachV.z + 45 ) );
		for ( const desc of data.missingIslands() ) await data.generateIslandAsync( desc, ( p ) => { if ( p.label ) progress( p.label + '…' ); } );
		data.refill();

		const beachPos = new Vector3( beachV.x - data.offsetX, 0, beachV.z - data.offsetZ );
		beachPos.y = data.heightAt( beachPos.x, beachPos.z );
		const boatPos = new Vector3( boatV.x - data.offsetX, 0, boatV.z - data.offsetZ );
		this.spawnInfo = { beachPos, boatPos, yaw: spawn.beach.yaw, heading: spawn.boat.heading };

		// tidewater's layout object is runtime configuration: point its spawn
		// and dock at this archipelago's beach (the module itself is untouched)
		WORLD.start.position.copy( beachPos );
		WORLD.start.yaw = spawn.beach.yaw;
		WORLD.spawn.position.copy( beachPos );
		WORLD.spawn.yaw = spawn.beach.yaw;
		WORLD.boatDock.position.copy( boatPos );
		WORLD.boatDock.heading = spawn.boat.heading;
		// (WORLD.reef is handled by islands/park-reef.js, imported first
		// above: Terrain.js bakes the reef centre into its shader at
		// module-evaluation time, before any of this code runs.)

		progress( 'Shores…' );
		await nextFrame();
		// (prepareShoreField: arrival times carried into the cells the swell never reaches, so the surf's phase is sane everywhere)
		const shoreField = prepareShoreField( computeShoreField( data, { res: 512, swellDir: [ WORLD.swellDir.x, WORLD.swellDir.y ] } ) );
		const terrainGPU = this.terrainGPU = new TerrainGPU( data, shoreField );
		const terrain = this.terrain = new Terrain( { scene, terrainData: data, terrainGPU, renderer, gridSize: profile.terrainGrid } );
		terrain.mesh.material.appliesHillShadow = true;
		for ( const entry of data.islands.values() ) if ( entry.grid ) this.addHorizon( entry.desc );

		// ---- the ocean is not simulated in this variant (see the header): the sea's sheet, the light under it
		// and the caustic net are set up below (water/). The terrain heightfield is untouched, and the terrain
		// material keeps its built-in static damp band along the waterline.
		// the beds of the lakes, rivers and wetlands: each its own ground (freshwater/BedShading.js)
		terrain.freshBed = createFreshBed();
		terrain.finalizeMaterial();

		installGroundBounce( { terrain: terrainGPU, clouds } );
		// light under water (water/WaterLight.js): the water column's own tint on the sun and the sky, and the
		// caustic net — lighting hooks reading one texture baked at load. Nothing is computed per frame.
		const waterLight = this.waterLight = installWaterLight( { terrainGPU, clouds } );

		const sceneRenderer = this.sceneRenderer = new SceneRenderer( renderer, scene, camera );
		sceneRenderer.setSize( engine.width, engine.height );
		sceneRenderer.background = sky.background;
		// the half-float depth copy only fed isle23's screen-space reflection march: nothing reads it here
		sceneRenderer.depthHalf = false;
		const onResize = () => {

			sceneRenderer.setSize( engine.width, engine.height );
			if ( this.clouds ) this.clouds.resolutionScale = engine.renderScale;

		};
		if ( Array.isArray( engine.onResize ) ) engine.onResize.push( onResize ); else engine.onResize = onResize;

		// ---- the water (water/): ONE sheet for the sea and ONE merged mesh for every lake, river and marsh, shaded
		// as isle23's water was, from two textures baked once at load and the frame's own opaque copy. Two draw
		// calls; no pass, no target and no compute of its own.
		progress( 'The sea, the lakes and the rivers…' );
		const water = this.water = new WaterSheets( { scene, data, terrainGPU, camera, sceneRenderer, clouds, quality: this.qualityName, swellDir: WORLD.swellDir } );
		water.setShoreField( shoreField ); // the travel-time field the surf runs up the beaches on
		// the swimmer's and the boat's water: the same three sines, on the processor (?dry: no water in the physics)
		const dry = new URLSearchParams( location.search ).has( 'dry' );
		const query = this.query = dry ? new DryQuery() : new SheetQuery( water );

		// ---- the boat (tidewater's model + controller; no spray, no wake,
		// no hull mask — those were water. With no buoyancy the controller's
		// own terrain grounding settles the hull on the ground.)
		progress( 'The boat…' );
		const boat = this.boat = new BoatModel();
		scene.add( boat.group );
		boat.group.position.copy( WORLD.boatDock.position );
		boat.group.rotation.y = WORLD.boatDock.heading;
		// the boat is lit through the water column where it is under it (no caustic net on its paint), and the sea
		// is kept out of its hull (the scene renderer's hull mask, read by the sheets)
		boat.group.traverse( ( o ) => {

			if ( o.material ) for ( const mat of Array.isArray( o.material ) ? o.material : [ o.material ] ) mat.underwaterLighting = 'lite';

		} );
		sceneRenderer.addHullMask( boat.createHullVolumeGeometry(), boat.group );
		const colliders = this.colliders = new Colliders(); // empty: no village/pier geometry in an archipelago
		const boatCtl = this.boatCtl = new BoatController( { model: boat, query, terrain: data, colliders } );

		// ---- the player, driven by island29's control scheme
		const input = this.input = new InputFacade( new Input( engine.canvas ) );
		const player = this.player = new Player( { camera, input, terrain: data, colliders, query, boat: boatCtl, reef: null } );
		this.lookCam = new LookCam();
		this.lookCam.yaw = spawn.beach.yaw + Math.PI; // start looking out to sea, island behind… (orbit pos behind player)

		// sun/time, clouds + weather controls: bound to the LIVE systems
		// (the very objects above), with the game's own panel values and
		// push semantics (see islands/EnvControls.js). Creating it starts
		// the day/night cycle: advance on, at the gentle default rate.
		const envControls = this.envControls = createEnvControls( {
			settings: this.settings, fft: water.seaState, shore: water.shoreState, breakers: null, caustics: waterLight, clouds, globals: G, math: MathUtils,
		} );
		envControls.setValue( 'clarity', 1.4 );
		envControls.setValue( 'wind', 5.2 );
		envControls.setValue( 'whitecaps', 0.28 );
		envControls.setValue( 'swell', 0.36 );

		this.hud = new Hud( {
			facade: input,
			onMode: ( m ) => this.setMode( m ),
			onQuality: ( q ) => this.setQuality( q ),
			env: envControls,
		} );
		this.hud.setQualityUI( this.qualityName, profile.height + 'p' );
		this.bindCanvasGestures();
		this.bindKeys();

		// ---- fresh water's growth, without the water (freshwater/): the kelp, weed, lilies and reeds of
		// the lakes, rivers and wetlands, and the stones, wood and tufts on their beds — placed by the bed
		// under the old water line, standing now on the dry beds. The frame's present pass is the plain
		// tonemap (the underwater view went with the water).
		progress( 'Lakes, rivers and wetlands…' );
		this.freshwater = new Freshwater( { scene, data, quality: this.qualityName } );
		// the frame's last pass: presentation, and the view from inside the water when the eye is under it
		this.present = new UnderwaterPresent( { sceneRenderer } );
		progress( 'Palms, meadows and island flora…' );
		await nextFrame();
		this.flora = new IslandFlora( { scene, data, terrainGPU, quality: this.qualityName, spawnPos: beachPos } );
		this.grass = new GrassCover( { scene, data, terrainGPU, quality: this.qualityName } );
		this.airMotes = new AirMotes( {
			terrain: terrainGPU, clouds, csm: shadows,
			count: this.qualityName === 'high' ? 2800 : this.qualityName === 'balanced' ? 1800 : 900,
			box: 14,
		} );
		scene.add( this.airMotes.mesh );
		this.flora.warm( beachPos, 165 );
		this.grass.warm( beachPos, 120 );
		// isle20's procedural seakelp, grown on the seabed (engine APIs match — no shim).
		progress( 'Growing seakelp on the seabed…' );
		await nextFrame();
		this.marine = new Marine( { scene, data, terrain, terrainGPU, quality: this.qualityName } );
		player.reef = this.marine;
		// Draw seakelp FIRST inside the opaque HDR pass (early-Z rejects hidden seabed); additive glints after opaques
		sceneRenderer.onOpaqueEarly = ( rp ) => this.marine.drawOpaque( rp );
		sceneRenderer.onOpaquePass = ( rp ) => this.marine.drawGlints( rp );
		await this.marine.warm( boatPos, KELP_RADIUS );
		G.exposure.value = this.settings.exposure;
		this.updateSun();
		progress( 'Compiling shaders…' );
		await GPU.pipelinesReady();
		for ( let i = 0; i < 3; i ++ ) {

			this.frame( 1 / 60 );
			await GPU.queue.onSubmittedWorkDone();
			// Mesh pipelines are requested by the first actual draw, after the
			// compute warm-up above. Do not expose a half-compiled island on mobile.
			await GPU.pipelinesReady();

		}
		const groundPipelines = [ ...renderer.pipelines.values() ].filter( ( p ) => p.label === 'Terrain main' || p.label === 'Island horizon main' );
		if ( groundPipelines.length < 2 || groundPipelines.some( ( p ) => ! p.handle.pipeline ) ) {

			throw new Error( 'The ground shader did not compile on this WebGPU device.' );

		}
		engine.start( ( dt ) => this.frame( dt ) );

	}

	// ------------------------------------------------------------ input gestures
	bindCanvasGestures() {

		const canvas = this.engine.canvas;
		const pointers = new Map();
		let pinchD = 0;
		canvas.addEventListener( 'pointerdown', ( e ) => {

			pointers.set( e.pointerId, { x: e.clientX, y: e.clientY } );
			if ( pointers.size === 2 ) {

				const [ a, b ] = [ ... pointers.values() ];
				pinchD = Math.hypot( a.x - b.x, a.y - b.y );

			}
			// desktop: click to pointer-lock for mouse look (the game's Input
			// also drags-looks without lock)
			if ( e.pointerType === 'mouse' && this.mode !== 'look' ) this.input.real.requestLock();

		} );
		canvas.addEventListener( 'pointermove', ( e ) => {

			const p = pointers.get( e.pointerId );
			if ( ! p ) return;
			const dx = e.clientX - p.x, dy = e.clientY - p.y;
			p.x = e.clientX;
			p.y = e.clientY;
			if ( pointers.size === 2 ) {

				const [ a, b ] = [ ... pointers.values() ];
				const nd = Math.hypot( a.x - b.x, a.y - b.y );
				if ( pinchD > 0 && nd > 0 ) {

					if ( this.mode === 'look' ) this.lookCam.zoom( pinchD / nd );
					else if ( this.player.mode === 'boat' ) this.input.addWheel( ( pinchD - nd ) * 0.02 );

				}
				pinchD = nd;
				return;

			}
			if ( e.pointerType === 'touch' ) {

				if ( this.mode === 'look' ) this.lookCam.orbit( dx, dy );
				else this.input.addLook( dx * 1.6, dy * 1.6 ); // touch drag look (Player scales by 0.0022/px)

			}

		} );
		const end = ( e ) => { pointers.delete( e.pointerId ); };
		canvas.addEventListener( 'pointerup', end );
		canvas.addEventListener( 'pointercancel', end );
		canvas.addEventListener( 'wheel', ( e ) => {

			if ( this.mode === 'look' ) this.lookCam.zoom( 1 + Math.sign( e.deltaY ) * 0.09 );

		}, { passive: true } );

	}

	bindKeys() {

		window.addEventListener( 'keydown', ( e ) => {

			if ( e.code === 'Digit1' ) this.setMode( 'look' );
			else if ( e.code === 'Digit2' ) this.setMode( 'walk' );
			else if ( e.code === 'Digit3' ) this.setMode( 'boat' );
			else if ( e.code === 'KeyH' ) this.hud.toggle();
			// the game's own time key (App.js: T toggles the running day)
			else if ( e.code === 'KeyT' && this.envControls ) {

				this.envControls.setAdvance( ! this.envControls.state.advance );
				this.hud.refreshEnv();

			}

		} );

	}

	// ------------------------------------------------------------ the floating origin
	addHorizon( desc ) {

		if ( this.horizons.has( desc.key ) ) return;
		const grid = this.data.gridFor( desc );
		if ( grid ) this.horizons.set( desc.key, new HorizonTerrain( {
			scene: this.scene, data: this.data, grid,
			gridSize: this.qualityName === 'light' ? 24 : 32,
		} ) );

	}

	// When the player strays past SHIFT_AT, translate the whole local world
	// back by a multiple of SHIFT_STEP and refill the terrain window at the
	// new virtual offset. Virtual positions (local + offset) never change,
	// so the terrain underfoot is identical before and after.
	async maybeShift( destination = null ) {

		if ( this.shifting ) return;
		const p = destination ? { x: destination.vx - this.data.offsetX, z: destination.vz - this.data.offsetZ } : this.player.position;
		if ( Math.abs( p.x ) < SHIFT_AT && Math.abs( p.z ) < SHIFT_AT ) return;
		const dx = Math.round( p.x / SHIFT_STEP ) * SHIFT_STEP;
		const dz = Math.round( p.z / SHIFT_STEP ) * SHIFT_STEP;
		if ( dx === 0 && dz === 0 ) return;
		this.shifting = true;
		try {

			const data = this.data;
			// Discover/generate the next window before moving the live one. In
			// particular a long map teleport must not render the old heightmap
			// underneath the new camera while the generator yields frames.
			const oldX = data.offsetX, oldZ = data.offsetZ;
			data.setOffset( oldX + dx, oldZ + dz );
			const missing = data.missingIslands();
			data.setOffset( oldX, oldZ );
			if ( missing.length ) {

				showLoader( 'Raising new islands…' );
				await nextFrame();
				for ( const desc of missing ) await data.generateIslandAsync( desc, ( p ) => { if ( p.label ) showLoader( p.label + '…' ); } );

			}
			data.setOffset( oldX + dx, oldZ + dz );
			data.refill();
			this.refreshTerrainGPU();
			for ( const desc of missing ) this.addHorizon( desc );
			for ( const horizon of this.horizons.values() ) horizon.rebase();

			// translate every local-space state by -delta
			const sub = ( v ) => { v.x -= dx; v.z -= dz; };
			sub( this.player.position );
			sub( this.camera.position );
			sub( this.boatCtl.position );
			sub( this.boatCtl.mooring.anchor );
			if ( this.boatCtl.bowWorld ) sub( this.boatCtl.bowWorld );
			if ( this.boatCtl.sternWorld ) sub( this.boatCtl.sternWorld );
			sub( this.lookCam.target );
			sub( this.lookCam.pos );
			this.boatCtl.apply(); // re-sync the model group to the shifted physics state
			hideLoader();

		} finally {

			this.shifting = false;

		}

	}

	// push the refilled window into the EXISTING TerrainGPU textures (the
	// terrain mesh, water and shore shaders all sample these — no material
