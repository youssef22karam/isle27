// ============================================================================
// Marine — Procedural Underwater World (Seakelp, Reefs, Canyons, Wildlife)
// Horizon- and frustum-driven streaming & rendering: loads and draws only what
// lies inside the user's visible underwater horizon, using multi-band LODs and
// 8-triangle cross-plane kelp column imposters to stay well under 2M triangles.
// ============================================================================
import { GPU, FrameUniforms, G, SCENE_FORMATS, DEPTH_FORMAT } from '../engine/webgpu.js';
import { Frustum, Matrix4 } from '../engine/math/index.js';
import {
	VS, CELL_N, CHUNK_W, NX_C, NY_C, NZ_C, OY_REL, SUBCELLS, CELLW, NCHUNK,
	KELP_RADIUS, KELP_TIERS, chunkDist2,
	clamp,
} from './SeakelpMath.js';
import {
	zoneP, gatherChunkPrims, sampleChunkBaseGrid, sampleBaseY,
	buildChunkTerrain, populateChunk, buildAllSeakelpMeshes,
} from './SeakelpWorld.js';
import { createSeakelpShaders } from './SeakelpShaders.js';

const { sqrt, min, max, abs, floor, hypot, cos, atan, PI } = Math;

const MAX_ACTIVE_CHUNKS = 64;
const CHUNK_UBO_STRIDE = 256;
// Kelp distance LOD (metres x det): 6-row leaves near, 4-row leaves mid-range,
// cross-plane 8-tri column imposters beyond KELP_FLAT (+- KELP_XB cross-fade)
const KELP_NEAR = 14, KELP_FLAT = 32, KELP_XB = 6;
const _frust = new Frustum();
const _vpMat = new Matrix4();
const CE = new Float64Array( [ 0, 0, 0, 0.375, 0, 0, - 0.375, 0, 0, 0, 0.375, 0, 0, - 0.375, 0, 0, 0, 0.375, 0, 0, - 0.375 ] );
const CS = new Float64Array( 7 );
const _probeSample = { h: 0, wet: 0, swamp: 0, fresh: 0, body: 1, level: 0, seaDist: 0 };

export class Marine {

	constructor( { scene, data, terrain = null, terrainGPU = null, quality = 'balanced' } ) {

		this.scene = scene;
		this.data = data;
		this.terrain = terrain;
		this.terrainGPU = terrainGPU;
		this.quality = quality;

		const tier = KELP_TIERS[ quality ] || KELP_TIERS.balanced;
		const LV = quality === 'light' ? 2 : quality === 'balanced' ? 1 : 0;
		const THIN = quality === 'light' ? 2 : 1;
		this.tier = tier;
		this.LV = LV;
		this.THIN = THIN;
		this.SHADOW = tier.shadow;
		this.baseReach = tier.reach;
		this.aboveReach = tier.aboveReach;
		this.aboveMaxDepth = tier.aboveMaxDepth;
		this.murkStart = tier.murkStart;
		this.murkEnd = tier.murkEnd;
		this.keepRadius = tier.reach + 44;
		this.R_LOAD = Math.ceil( tier.reach / CHUNK_W );
		this.det = tier.det;
		this.maxActive = min( tier.maxActive, MAX_ACTIVE_CHUNKS );
		this.shadowStep = tier.shadowStep;
		this.buildGap = tier.buildGap;

		const device = this.device = GPU.device;
		const Q = this.queue = GPU.queue;
		const TU = GPUTextureUsage, BU = GPUBufferUsage, SS = GPUShaderStage;
		const HDR = SCENE_FORMATS[ 0 ];
		const DEPTH = DEPTH_FORMAT;

		const mod = ( code ) => device.createShaderModule( { code } );
		this._buf = ( arr, usage ) => {
			const srcByteLen = arr.byteLength || 0;
			const aligned = max( 4, ( srcByteLen + 3 ) & ~ 3 );
			const b = device.createBuffer( { size: aligned, usage: usage | BU.COPY_DST } );
			if ( srcByteLen > 0 ) {
				if ( srcByteLen === aligned ) {
					Q.writeBuffer( b, 0, arr.buffer || arr, arr.byteOffset || 0, srcByteLen );
				} else {
					const tmp = new Uint8Array( aligned );
					tmp.set( arr.buffer ? new Uint8Array( arr.buffer, arr.byteOffset, srcByteLen ) : new Uint8Array( arr ) );
					Q.writeBuffer( b, 0, tmp );
				}
			}
			return b;
		};
		const tex = ( w, h, format, usage, mips = 1 ) => device.createTexture( {
			size: [ w, h, 1 ], format, usage, mipLevelCount: mips, dimension: '2d',
		} );

		const { W_DENS, W_DETAIL, W_MIP, W_SOLID, W_LEAF, W_ANIM } = createSeakelpShaders( {
			LV, SHADOW: this.SHADOW || 1024, SHADOWS: this.SHADOW > 0,
		} );

		// Samplers & static GPU textures
		this.sRep = device.createSampler( {
			addressModeU: 'repeat', addressModeV: 'repeat',
			magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
			maxAnisotropy: LV > 1 ? 1 : LV === 1 ? 4 : 8,
		} );
		this.sClamp = device.createSampler( { magFilter: 'linear', minFilter: 'linear' } );
		this.sCmp = device.createSampler( { compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' } );
		this.tShadow = tex( max( 1, this.SHADOW ), max( 1, this.SHADOW ), DEPTH, TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING );
		this.tShadowView = this.tShadow.createView();
		this.tDummy = tex( 1, 1, DEPTH, TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING );
		this.tDummyView = this.tDummy.createView();
		this.tDetail = tex( 1024, 1024, 'rgba8unorm', TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING, 11 );

		// struct G of the seakelp shaders: 60 floats + underwater murk (fogc, fogp) = 68
		this.UB = new Float32Array( 68 );
		this.UBS = new Float32Array( 68 );
		this.ubo = device.createBuffer( { size: 272, usage: BU.UNIFORM | BU.COPY_DST } );
		this.uboS = device.createBuffer( { size: 272, usage: BU.UNIFORM | BU.COPY_DST } );

		// Dynamic-offset uniform buffer for per-chunk local & virtual origins
		this.chunkUBData = new Float32Array( ( MAX_ACTIVE_CHUNKS * CHUNK_UBO_STRIDE ) / 4 );
		this.uboChunks = device.createBuffer( { size: MAX_ACTIVE_CHUNKS * CHUNK_UBO_STRIDE, usage: BU.UNIFORM | BU.COPY_DST } );

		const VF = SS.VERTEX | SS.FRAGMENT;
		const fallbackH = tex( 4, 4, 'r16float', TU.TEXTURE_BINDING | TU.COPY_DST );
		const hView = terrainGPU && terrainGPU.shadowHeightTexture ? terrainGPU.shadowHeightTexture.view() : fallbackH.createView();

		const bgl0 = device.createBindGroupLayout( { entries: [
			{ binding: 0, visibility: VF, buffer: {} },
			{ binding: 1, visibility: VF, sampler: {} },
			{ binding: 2, visibility: VF, sampler: {} },
			{ binding: 3, visibility: VF, sampler: { type: 'comparison' } },
			{ binding: 4, visibility: VF, texture: { sampleType: 'depth' } },
			{ binding: 5, visibility: VF, texture: {} },
			{ binding: 6, visibility: VF, texture: {} },
		] } );
		const bgl1 = device.createBindGroupLayout( { entries: [
			{ binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
		] } );

		const mkBG0 = ( u, shView ) => device.createBindGroup( { layout: bgl0, entries: [
			{ binding: 0, resource: { buffer: u } },
			{ binding: 1, resource: this.sRep },
			{ binding: 2, resource: this.sClamp },
			{ binding: 3, resource: this.sCmp },
			{ binding: 4, resource: shView },
			{ binding: 5, resource: this.tDetail.createView() },
			{ binding: 6, resource: hView },
		] } );
		this.bg0 = mkBG0( this.ubo, this.tShadowView );
		this.bg0s = mkBG0( this.uboS, this.tDummyView );
		this.bgChunks = device.createBindGroup( { layout: bgl1, entries: [
			{ binding: 0, resource: { buffer: this.uboChunks, size: 16 } },
		] } );

		const pl = device.createPipelineLayout( { bindGroupLayouts: [ bgl0, bgl1 ] } );

		// Vertex buffer layouts
		const A = ( shaderLocation, offset, format ) => ( { shaderLocation, offset, format } );
		const vbSolid = { arrayStride: 16, attributes: [ A( 0, 0, 'float32x3' ), A( 1, 12, 'snorm8x4' ) ] };
		const ibSolid = { arrayStride: 48, stepMode: 'instance', attributes: [ A( 2, 0, 'float32x4' ), A( 3, 16, 'float32x4' ), A( 4, 32, 'float32x4' ) ] };
		const ibLeaf = { arrayStride: 36, stepMode: 'instance', attributes: [ A( 0, 0, 'float32x4' ), A( 1, 16, 'float32x4' ), A( 2, 32, 'unorm8x4' ) ] };
		const ibAnim = { arrayStride: 32, stepMode: 'instance', attributes: [ A( 2, 0, 'float32x4' ), A( 3, 16, 'float32x4' ) ] };
		const ibGlint = { arrayStride: 32, stepMode: 'instance', attributes: [ A( 0, 0, 'float32x4' ), A( 1, 16, 'float32x4' ) ] };

		const scenePipe = ( m, vsE, fsE, buffers, o = {} ) => device.createRenderPipeline( {
			layout: pl,
			vertex: { module: m, entryPoint: vsE, buffers, constants: o.constants },
			fragment: { module: m, entryPoint: fsE, targets: [ { format: HDR, blend: o.blend } ] },
			primitive: { topology: o.strip ? 'triangle-strip' : 'triangle-list', cullMode: o.cull || 'none' },
			depthStencil: { format: DEPTH, depthWriteEnabled: ! o.blend, depthCompare: 'greater' },
		} );
		const shadowPipe = ( m, vsE, buffers, o = {} ) => device.createRenderPipeline( {
			layout: pl,
			vertex: { module: m, entryPoint: vsE, buffers, constants: o.constants },
			primitive: { topology: o.strip ? 'triangle-strip' : 'triangle-list', cullMode: o.cull || 'none' },
			depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5 },
		} );

		const mSolid = mod( W_SOLID ), mLeaf = mod( W_LEAF ), mAnim = mod( W_ANIM );
		this.pTerrain = scenePipe( mSolid, 'vs', 'fs', [ vbSolid, ibSolid ], { cull: 'back' } );
		this.pSolid = scenePipe( mSolid, 'vs', 'fs', [ vbSolid, ibSolid ] );
		// Kelp distance LOD: 6-row leaves near -> 4-row dissolving mid -> 8-tri cross-plane column imposter far
		const impFar = Math.ceil( this.baseReach / this.det );
		this.pLeaf = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 6, FAR: impFar } } );
		this.pLeaf5 = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 4, XF: KELP_FLAT, XB: KELP_XB, FAR: impFar } } );
		this.pKelpImp = scenePipe( mLeaf, 'vsImp', 'fsImp', [ ibLeaf ], { constants: { XF: KELP_FLAT, XB: KELP_XB, FAR: impFar } } );
		this.pLeafS = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 3, FAR: 54 } } );
		this.pLeafF = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 3, FAR: impFar } } );
		this.pFish = scenePipe( mAnim, 'vsFish', 'fsFish', [ vbSolid, ibAnim ] );
		this.pManta = scenePipe( mAnim, 'vsManta', 'fsManta', [ vbSolid, ibAnim ] );
		const ADD = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
		this.pGl = scenePipe( mLeaf, 'vsGl', 'fsGl', [ ibGlint ], { strip: true, blend: ADD, constants: { ROWS: 7 } } );
		this.pSolidSh = shadowPipe( mSolid, 'vs', [ vbSolid, ibSolid ] );
		this.pTerrSh = shadowPipe( mSolid, 'vs', [ vbSolid, ibSolid ], { cull: 'front' } );
		this.pLeafSh = shadowPipe( mLeaf, 'vs', [ ibLeaf ], { strip: true, constants: { ROWS: 3 } } );

		// Bake procedural tileable 1024x1024 rock detail texture + 11 mips once
		{
			const mDet = mod( W_DETAIL );
			const pDet = device.createRenderPipeline( {
				layout: 'auto',
				vertex: { module: mDet, entryPoint: 'vs' },
				fragment: { module: mDet, entryPoint: 'fs', targets: [ { format: 'rgba8unorm' } ] },
			} );
			const bglMip = device.createBindGroupLayout( { entries: [
				{ binding: 0, visibility: SS.FRAGMENT, texture: {} },
				{ binding: 1, visibility: SS.FRAGMENT, sampler: {} },
			] } );
			const mMip = mod( W_MIP );
			const pMip = device.createRenderPipeline( {
				layout: device.createPipelineLayout( { bindGroupLayouts: [ bglMip ] } ),
				vertex: { module: mMip, entryPoint: 'vs' },
				fragment: { module: mMip, entryPoint: 'fsMip', targets: [ { format: 'rgba8unorm' } ] },
			} );
			const e = device.createCommandEncoder();
			let r = e.beginRenderPass( { colorAttachments: [ {
				view: this.tDetail.createView( { baseMipLevel: 0, mipLevelCount: 1 } ),
				loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ],
			} ] } );
			r.setPipeline( pDet ); r.draw( 3 ); r.end();
			for ( let i = 1; i < 11; i ++ ) {
				const prevView = this.tDetail.createView( { baseMipLevel: i - 1, mipLevelCount: 1 } );
				const curView = this.tDetail.createView( { baseMipLevel: i, mipLevelCount: 1 } );
				const bg = device.createBindGroup( { layout: bglMip, entries: [
					{ binding: 0, resource: prevView },
					{ binding: 1, resource: this.sClamp },
				] } );
				r = e.beginRenderPass( { colorAttachments: [ {
					view: curView, loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ],
				} ] } );
				r.setPipeline( pMip ); r.setBindGroup( 0, bg ); r.draw( 3 ); r.end();
			}
			r = e.beginRenderPass( {
				colorAttachments: [],
				depthStencilAttachment: { view: this.tDummyView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
			} );
			r.end();
			Q.submit( [ e.finish() ] );
		}

		// Build all 35 shared static procedural meshes (near + mid + far LODs)
		this.meshes = buildAllSeakelpMeshes( LV );
		let nV = 0, nI = 0;
		for ( const m of this.meshes ) { m.v0 = nV; m.i0 = nI; nV += m.nv; nI += m.ib.length; }
		const allV = new Uint8Array( nV * 16 ), allI = new Uint32Array( nI );
		for ( const m of this.meshes ) { allV.set( new Uint8Array( m.vb ), m.v0 * 16 ); allI.set( m.ib, m.i0 ); }
		this.vbMesh = this._buf( allV, BU.VERTEX );
		this.ibMesh = this._buf( allI, BU.INDEX );
		this.MANTA = this.meshes[ 12 ];
		this.FISH = this.meshes[ 13 ];

		// Persistent GPU buffers for W_DENS chunk compute pass
		this.pDens = device.createComputePipeline( { layout: 'auto', compute: { module: mod( W_DENS ), entryPoint: 'main' } } );
		this.densSize = NX_C * NY_C * NZ_C * 4;
		this.baseGridSize = NX_C * NZ_C * 8;
		this.uDensBuf = new ArrayBuffer( 64 );
		this.uuDens = new Uint32Array( this.uDensBuf );
		this.ufDens = new Float32Array( this.uDensBuf );
		this.buDens = device.createBuffer( { size: 64, usage: BU.UNIFORM | BU.COPY_DST } );
		this.bpDens = device.createBuffer( { size: 65536, usage: BU.STORAGE | BU.COPY_DST } );
		this.bhDens = device.createBuffer( { size: this.baseGridSize, usage: BU.STORAGE | BU.COPY_DST } );
		this.bdDens = device.createBuffer( { size: this.densSize, usage: BU.STORAGE | BU.COPY_SRC } );
		this.brDens = device.createBuffer( { size: this.densSize, usage: BU.MAP_READ | BU.COPY_DST } );
		this.bgDens = device.createBindGroup( {
			layout: this.pDens.getBindGroupLayout( 0 ),
			entries: [
				{ binding: 0, resource: { buffer: this.buDens } },
				{ binding: 1, resource: { buffer: this.bdDens } },
				{ binding: 2, resource: { buffer: this.bpDens } },
				{ binding: 3, resource: { buffer: this.bhDens } },
			],
		} );
		this._chunkD = new Float32Array( NX_C * NY_C * NZ_C );
		this._baseGrid = new Float32Array( NX_C * NZ_C * 2 );

		// Streaming & render state
		this.chunksMap = new Map();
		this.activeChunks = [];
		this.visChunks = [];
		this.frameTris = 0;
		this.drawCalls = 0;
		this.reach = this.baseReach;
		this.streamingBusy = false;
		this.shCX = 1e9;
		this.shCY = 1e9;
		this.shCZ = 1e9;
		this._lastSunX = 99;
		this._lastSunY = 99;
		this._lastSunZ = 99;
		this._lastOffsetX = NaN;
		this._lastOffsetZ = NaN;
		this.shadowDirty = this.SHADOW > 0;
		this._sun = [ 0.25, 0.94, - 0.22 ];
		this._camState = { cx: 0, cy: 0, cz: 0, fx: 0, fy: 0, fz: - 1, rx: 1, ry: 0, rz: 0, ux: 0, uy: 1, uz: 0, tanX: 0.8, tanY: 0.6 };
		this._planes = new Float32Array( 24 ); // 6 exact frustum planes: [nx, ny, nz, d]
		this._planesAbs = new Float32Array( 18 ); // precomputed |nx|, |ny|, |nz|
		this._maskBits = new Uint32Array( 4 );
		this._tick = 0;
		this._nextBuildT = 0;
		this._under = false;
		this._inlandDive = false;
		this._sea = 0;

	}

	_yield() {

		return new Promise( ( r ) => setTimeout( r, 0 ) );

	}

	async buildChunk( cx, cz, staged = true ) {

		const key = `${ cx },${ cz }`;
		if ( this.chunksMap.has( key ) ) return this.chunksMap.get( key );

		const seaLevel = G.seaLevel.value || 0;
		const hasSea = sampleChunkBaseGrid( this.data, cx, cz, seaLevel, this._baseGrid );
		if ( ! hasSea ) {
			const emptyObj = { cx, cz, key, empty: true, x0: cx * CHUNK_W, z0: cz * CHUNK_W };
			this.chunksMap.set( key, emptyObj );
			return emptyObj;
		}

		const pr = gatherChunkPrims( cx, cz );
		const ox = ( cx * CELL_N - 2 ) * VS, oz = ( cz * CELL_N - 2 ) * VS;
		this.uuDens[ 0 ] = NX_C; this.uuDens[ 1 ] = NY_C; this.uuDens[ 2 ] = NZ_C; this.uuDens[ 3 ] = 0;
		this.ufDens[ 4 ] = ox; this.ufDens[ 5 ] = OY_REL; this.ufDens[ 6 ] = oz; this.ufDens[ 7 ] = VS;
		this.uuDens[ 8 ] = pr.counts[ 0 ]; this.uuDens[ 9 ] = pr.counts[ 1 ]; this.uuDens[ 10 ] = pr.counts[ 2 ]; this.uuDens[ 11 ] = pr.counts[ 3 ];
		this.ufDens[ 12 ] = seaLevel; this.ufDens[ 13 ] = 0; this.ufDens[ 14 ] = 0; this.ufDens[ 15 ] = 0;

		const Q = this.queue;
		Q.writeBuffer( this.buDens, 0, this.uDensBuf );
		Q.writeBuffer( this.bpDens, 0, pr.buf.buffer, pr.buf.byteOffset, min( pr.buf.byteLength, 65536 ) );
		Q.writeBuffer( this.bhDens, 0, this._baseGrid );

		const e = this.device.createCommandEncoder();
		const c = e.beginComputePass();
		c.setPipeline( this.pDens );
		c.setBindGroup( 0, this.bgDens );
		c.dispatchWorkgroups( NX_C / 4, NY_C / 4, NZ_C / 4 );
		c.end();
		e.copyBufferToBuffer( this.bdDens, 0, this.brDens, 0, this.densSize );
		Q.submit( [ e.finish() ] );

		await this.brDens.mapAsync( GPUMapMode.READ );
		this._chunkD.set( new Float32Array( this.brDens.getMappedRange() ) );
		this.brDens.unmap();

		const T = buildChunkTerrain( this._chunkD, this._baseGrid, cx, cz );
		if ( T.ni === 0 ) {
			const emptyObj = { cx, cz, key, empty: true, x0: cx * CHUNK_W, z0: cz * CHUNK_W };
			this.chunksMap.set( key, emptyObj );
			return emptyObj;
		}

		// Yield between surface-nets, scatter, and GPU upload during live streaming so frames stay smooth
		if ( staged ) await this._yield();
		const Wd = populateChunk( this._chunkD, T, this._baseGrid, cx, cz, seaLevel, this.LV, this.THIN );
		if ( staged ) await this._yield();
		const BU = GPUBufferUsage;

		const vbTerrain = this._buf( new Uint8Array( T.vb ), BU.VERTEX );
		const ibTerrain = this._buf( T.ib, BU.INDEX );
		const nSolid = Wd.solids.nSolid;
		const solidData = new Float32Array( ( nSolid + 1 ) * 12 );
		solidData.set( Wd.solids.data );
		solidData.set( [ 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0 ], nSolid * 12 );
		const ibSolids = this._buf( solidData, BU.VERTEX );
		const ibChunk = Wd.chunks.map( ( ch ) => this._buf( ch.data, BU.VERTEX ) );
		const ibProp = Wd.props.map( ( prp ) => this._buf( prp.data, BU.VERTEX ) );
		const ibBig = this._buf( new Uint8Array( Wd.big.buf ), BU.VERTEX );
		const ibBigF = this._buf( new Uint8Array( Wd.bigF.buf ), BU.VERTEX );
		const ibCols = this._buf( new Uint8Array( Wd.cols.buf ), BU.VERTEX );
		const ibSmall = this._buf( new Uint8Array( Wd.small.buf ), BU.VERTEX );
		const ibFish = this._buf( Wd.fish, BU.VERTEX );
		const ibManta = this._buf( Wd.mantas, BU.VERTEX );
		const ibGl = this._buf( Wd.glints.data, BU.VERTEX );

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
		if ( yMin > yMax ) { yMin = - 120; yMax = 0; }
		if ( floorMax < - 1e8 ) floorMax = yMax;

		for ( const o of [ Wd.big, Wd.bigF, Wd.cols, Wd.small, Wd.glints, ...Wd.chunks, ...Wd.props ] ) o.buf = o.data = null;
		T.vb = T.ib = T.wp = T.wn = T.vSea = T.smp = null;

		const chunkObj = {
			cx, cz, key, empty: false,
			x0: T.x0, z0: T.z0, ox: T.ox, oz: T.oz,
			yMin, yMax, floorMax,
			colD: T.colD,
			baseGrid: T.baseGrid,
			T: { start: T.start, lo: T.lo, hi: T.hi, ni: T.ni },
			Wd: {
				solids: { ranges: Wd.solids.ranges, nSolid },
				chunks: Wd.chunks,
				props: Wd.props,
				big: Wd.big,
				bigF: Wd.bigF,
				cols: Wd.cols,
				small: Wd.small,
				glints: Wd.glints,
				nFish: Wd.nFish,
				nManta: Wd.nManta,
			},
			vbTerrain, ibTerrain, ibSolids, ibChunk, ibProp,
			ibBig, ibBigF, ibCols, ibSmall, ibFish, ibManta, ibGl,
			_slot: 0, _dist2: 0, _dmin2: 0,
		};

		this.chunksMap.set( key, chunkObj );
		if ( this.SHADOW > 0 ) this.shadowDirty = true;
		return chunkObj;

	}

	destroyChunk( ch ) {

		if ( ch.empty ) return;
		ch.vbTerrain.destroy();
		ch.ibTerrain.destroy();
		ch.ibSolids.destroy();
		ch.ibBig.destroy();
		ch.ibBigF.destroy();
		ch.ibCols.destroy();
		ch.ibSmall.destroy();
		ch.ibFish.destroy();
		ch.ibManta.destroy();
		ch.ibGl.destroy();
		for ( const b of ch.ibChunk ) b.destroy();
		for ( const b of ch.ibProp ) b.destroy();

	}

	// Warm only the immediate coastal ring around the spawn position (never beyond this tier's visible horizon)
	async warm( pos, radius = KELP_RADIUS ) {

		const vx = pos.x + this.data.offsetX;
		const vz = pos.z + this.data.offsetZ;
		const camCX = floor( vx / CHUNK_W ), camCZ = floor( vz / CHUNK_W );
		const reach = min( radius, this.aboveReach );
		const r = min( this.R_LOAD, Math.ceil( reach / CHUNK_W ) );
		const coords = [];
		for ( let dz = - r; dz <= r; dz ++ ) {
			for ( let dx = - r; dx <= r; dx ++ ) {
				const d2 = chunkDist2( camCX + dx, camCZ + dz, vx, vz );
				if ( d2 < reach * reach ) coords.push( [ camCX + dx, camCZ + dz, d2 ] );
			}
		}
		coords.sort( ( a, b ) => a[ 2 ] - b[ 2 ] );
		this.streamingBusy = true;
		try {
			for ( const [ cx, cz ] of coords ) await this.buildChunk( cx, cz, false );
		} finally {
			this.streamingBusy = false;
		}

	}

	// Horizon- and view-driven streaming:
	//  - evicts chunks outside keepRadius
	//  - never loads chunks past the visible horizon (underwater murk reach / above-water optical reach)
	//  - never loads chunks behind the camera or below the view when looking above the sea horizon
	//  - skips deep ocean chunks while cruising above water, and skips while submerged in inland freshwater
	async _streamStep( camCX, camCZ, vx, vz, under, sea, localX, localY, localZ ) {

		if ( this.streamingBusy ) return;

		const keep2 = this.keepRadius * this.keepRadius;
		for ( const [ k, ch ] of this.chunksMap.entries() ) {
			if ( chunkDist2( ch.cx, ch.cz, vx, vz ) > keep2 ) {
				this.destroyChunk( ch );
				this.chunksMap.delete( k );
			}
		}

		// Nothing to stream when diving inside an inland lake/river/marsh, looking above the sea horizon, high above the sea, or over deep open water from the air
		if ( this._inlandDive || this._aboveHorizon ) return;
		if ( ! under ) {
			if ( localY - sea > 48 ) return;
			if ( sea - this.data.heightAt( localX, localZ ) > this.aboveMaxDepth + 18 ) return;
		}
		if ( performance.now() < this._nextBuildT ) return;

		const streamR = under ? this.baseReach : this.aboveReach;
		const streamR2 = streamR * streamR;
		const cs = this._camState;
		const hLen = hypot( cs.fx, cs.fz );
		const hfx = hLen > 0.15 ? cs.fx / hLen : 0;
		const hfz = hLen > 0.15 ? cs.fz / hLen : 0;
		const fovCone = min( PI * 0.88, atan( cs.tanX ) + 0.45 );
		const cosCone = cos( fovCone );
		const ox = this.data.offsetX, oz = this.data.offsetZ;

		let bestCX = 0, bestCZ = 0, bestScore = 1e9, found = false;
		const R = min( this.R_LOAD, Math.ceil( streamR / CHUNK_W ) );

		for ( let dz = - R; dz <= R; dz ++ ) {
			for ( let dx = - R; dx <= R; dx ++ ) {
				const cx = camCX + dx, cz = camCZ + dz;
				const key = `${ cx },${ cz }`;
				if ( this.chunksMap.has( key ) ) continue;

				const d2 = chunkDist2( cx, cz, vx, vz );
				if ( d2 >= streamR2 ) continue;
				const d = sqrt( d2 );

				const midVX = cx * CHUNK_W + CHUNK_W * 0.5;
				const midVZ = cz * CHUNK_W + CHUNK_W * 0.5;
				const mx = midVX - vx, mz = midVZ - vz;
				const ml = hypot( mx, mz ) || 1;
				const fwdDot = hLen > 0.15 ? ( mx * hfx + mz * hfz ) / ml : 1;

				// Outside the immediate 36 m safety ring around the player: load ONLY inside the visible horizon cone
				if ( d > 36 ) {
					if ( hLen > 0.15 && fwdDot < cosCone - ( CHUNK_W * 0.72 ) / ml ) continue;
					// Above water: skip chunks strictly below the bottom frustum plane (looking above the sea horizon)
					// and skip deep open-ocean chunks whose seabed cannot be seen through the water surface
					if ( ! under ) {
						const bx = midVX - ox, by = sea - this.aboveMaxDepth * 0.5, bz = midVZ - oz;
						const P = this._planes, A = this._planesAbs;
						// plane 2 = bottom frustum plane (with 6m margin for glancing down smoothly)
						if ( P[ 8 ] * bx + P[ 9 ] * by + P[ 10 ] * bz + P[ 11 ] + A[ 6 ] * ( CHUNK_W * 0.5 + 8 ) + A[ 7 ] * ( this.aboveMaxDepth * 0.5 + 4 ) + A[ 8 ] * ( CHUNK_W * 0.5 + 8 ) < 0 ) continue;
						this.data.worldSample( midVX, midVZ, _probeSample );
						if ( _probeSample.body <= 1 && ! _probeSample.wet && ( sea - _probeSample.h ) > this.aboveMaxDepth + 14 ) continue;
					}
				}

				const score = d * ( 1.15 - 0.35 * max( 0, fwdDot ) );
				if ( score < bestScore ) { bestScore = score; bestCX = cx; bestCZ = cz; found = true; }
			}
		}

		if ( found ) {
			this.streamingBusy = true;
			try {
				await this.buildChunk( bestCX, bestCZ, true );
			} catch ( err ) {
				console.error( 'Marine chunk build error:', err );
			} finally {
				this.streamingBusy = false;
				this._nextBuildT = performance.now() + this.buildGap;
			}
		}

	}

	_computeRefractedSun() {

		const s = G.sunDir.value;
		const eta = 1 / 1.333;
		const cosI = max( s.y, 0.05 );
		const k = max( 0, 1 - eta * eta * ( 1 - cosI * cosI ) );
		let lx = eta * s.x;
		let ly = sqrt( k );
		let lz = eta * s.z;
		const l = hypot( lx, ly, lz ) || 1;
		lx /= l; ly /= l; lz /= l;
		this._sun[ 0 ] = lx; this._sun[ 1 ] = ly; this._sun[ 2 ] = lz;

	}

	updateShadowMatrix( cx, cy, cz ) {

		this.shCX = cx; this.shCY = cy; this.shCZ = cz;
		const L = this._sun;
		const lr = [ L[ 1 ], - L[ 0 ], 0 ];
		const ll = hypot( lr[ 0 ], lr[ 1 ], lr[ 2 ] ) || 1;
		lr[ 0 ] /= ll; lr[ 1 ] /= ll;
		const lu = [ L[ 1 ] * lr[ 2 ] - L[ 2 ] * lr[ 1 ], L[ 2 ] * lr[ 0 ] - L[ 0 ] * lr[ 2 ], L[ 0 ] * lr[ 1 ] - L[ 1 ] * lr[ 0 ] ];
		const R = 160, d0 = - 140, d1 = 130, m = this.UBS;
		const tx = - ( lr[ 0 ] * cx + lr[ 1 ] * cy + lr[ 2 ] * cz ) / R;
		const ty = - ( lu[ 0 ] * cx + lu[ 1 ] * cy + lu[ 2 ] * cz ) / R;
		const tz = ( L[ 0 ] * cx + L[ 1 ] * cy + L[ 2 ] * cz + d1 ) / ( d1 - d0 );
		m[ 0 ] = lr[ 0 ] / R; m[ 4 ] = lr[ 1 ] / R; m[ 8 ] = lr[ 2 ] / R; m[ 12 ] = tx;
		m[ 1 ] = lu[ 0 ] / R; m[ 5 ] = lu[ 1 ] / R; m[ 9 ] = lu[ 2 ] / R; m[ 13 ] = ty;
		m[ 2 ] = - L[ 0 ] / ( d1 - d0 ); m[ 6 ] = - L[ 1 ] / ( d1 - d0 ); m[ 10 ] = - L[ 2 ] / ( d1 - d0 ); m[ 14 ] = tz;
		m[ 3 ] = 0; m[ 7 ] = 0; m[ 11 ] = 0; m[ 15 ] = 1;
		for ( let i = 0; i < 16; i ++ ) { this.UBS[ 16 + i ] = m[ i ]; this.UB[ 16 + i ] = m[ i ]; }
		for ( let i = 0; i < 3; i ++ ) { this.UB[ 48 + i ] = this.UBS[ 48 + i ] = L[ i ]; }
		this.UBS[ 32 ] = cx; this.UBS[ 33 ] = cy; this.UBS[ 34 ] = cz; this.UBS[ 35 ] = G.time.value;
		this.UBS[ 52 ] = 0; // res.x == 0 marks shadow pass
		this.UBS[ 58 ] = 1;
		this.UBS[ 59 ] = G.seaLevel.value || 0;
		this.queue.writeBuffer( this.uboS, 0, this.UBS );

	}

	update( _dt, camera, shifting = false, inlandDive = false ) {

		const ox = this.data.offsetX, oz = this.data.offsetZ;
		if ( ox !== this._lastOffsetX || oz !== this._lastOffsetZ ) {
			this._lastOffsetX = ox;
			this._lastOffsetZ = oz;
			if ( this.SHADOW > 0 ) this.shadowDirty = true;
		}

		camera.updateMatrixWorld();
		const e = camera.matrixWorld.elements;
		const cx = e[ 12 ], cy = e[ 13 ], cz = e[ 14 ];
		const rx = e[ 0 ], ry = e[ 1 ], rz = e[ 2 ];
		const ux = e[ 4 ], uy = e[ 5 ], uz = e[ 6 ];
		const fx = - e[ 8 ], fy = - e[ 9 ], fz = - e[ 10 ];
		const p11 = camera.projectionMatrix.elements[ 5 ] || 1.732;
		const p00 = camera.projectionMatrix.elements[ 0 ] || 1.0;
		const tanY = 1 / abs( p11 );
		const tanX = 1 / abs( p00 );

		const cs = this._camState;
		cs.cx = cx; cs.cy = cy; cs.cz = cz;
		cs.rx = rx; cs.ry = ry; cs.rz = rz;
		cs.ux = ux; cs.uy = uy; cs.uz = uz;
		cs.fx = fx; cs.fy = fy; cs.fz = fz;
		cs.tanX = tanX; cs.tanY = tanY;

		// Extract exact 6 inward-facing frustum planes from the camera's reversed-Z viewProj
		camera.matrixWorldInverse.copy( camera.matrixWorld ).invert();
		_vpMat.multiplyMatrices( camera.projectionMatrix, camera.matrixWorldInverse );
		_frust.setFromProjectionMatrix( _vpMat );
		const P = this._planes, A = this._planesAbs;
		for ( let i = 0; i < 6; i ++ ) {
			const pl = _frust.planes[ i ], n = pl.normal, o = i * 4, a = i * 3;
			P[ o ] = n.x; P[ o + 1 ] = n.y; P[ o + 2 ] = n.z; P[ o + 3 ] = pl.constant;
			A[ a ] = abs( n.x ); A[ a + 1 ] = abs( n.y ); A[ a + 2 ] = abs( n.z );
		}

		const sea = G.seaLevel.value || 0;
		const under = G.cameraUnderwater.value > 0.5;
		// Analytic horizon check: if eye is above sea level and the lowest screen ray points upward (minRayY >= 0),
		// no geometry at or below sea level can intersect the viewport anywhere.
		const minRayY = fy - abs( ry ) * tanX - abs( uy ) * tanY;
		const aboveHorizon = ! under && cy > sea + 0.15 && minRayY >= 0;
		this._under = under;
		this._inlandDive = !! inlandDive;
		this._aboveHorizon = aboveHorizon;
		this._sea = sea;

		const vx = cx + ox, vz = cz + oz;
