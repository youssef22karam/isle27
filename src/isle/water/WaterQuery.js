// The water under things, for the physics: isle23's ocean/WaterQuery.js interface (the player's swim checks, the
// boat's hull samples, the camera's water height) without its GPU. isle23 evaluated the FFT sea at up to 64 points
// in a compute pass and read the answers back a few frames late. Here the surface is three sines whose state is
// already on the processor (WaterSheets.surfaceAt), so the same 64 points cost a few hundred multiplications a
// frame and the answer is this frame's own: no pass, no read-back, no latency.
//
//   cpu[ i * 4 .. ]  = height of the surface, its unit normal's x and z, height of the bed
import { G } from '../engine/render/Frame.js';
const SLOTS = 64;
export class SheetQuery {
	// water: the WaterSheets (surfaceAt)
	constructor( water ) {
		this.water = water;
		this.inputs = new Float32Array( SLOTS * 4 );
		this.cpu = new Float32Array( SLOTS * 4 );
		this.resultInputs = new Float32Array( SLOTS * 4 );
		this.cpuValid = false;
		this.version = 0;
		this.resultTime = 0;
		this.latency = 0; // s: the answers are this frame's
		this.count = 1; // slot 0 is the camera, as in WaterQuery
		this.slots = new Map();
		this._s = {};
	}
	setCamera( x, z ) {
		this.inputs[ 0 ] = x;
		this.inputs[ 1 ] = z;
	}
	// allocate named slots (e.g. 'boatHull' -> its samples). Returns the first index.
	allocate( name, n ) {
		if ( this.slots.has( name ) ) return this.slots.get( name ).start;
		const start = this.count;
		if ( start + n > SLOTS ) throw new Error( 'SheetQuery: out of slots' );
		this.slots.set( name, { start, n } );
		this.count += n;
		return start;
	}
	setPoint( i, x, z ) {
		this.inputs[ i * 4 ] = x;
		this.inputs[ i * 4 + 1 ] = z;
	}
	// last results: { height, nx, nz, floor }
	get( i, out = {} ) {
		const c = this.cpu;
		out.height = c[ i * 4 ];
		out.nx = c[ i * 4 + 1 ];
		out.nz = c[ i * 4 + 2 ];
		out.floor = c[ i * 4 + 3 ];
		return out;
	}
	update() {
		const inp = this.inputs, out = this.cpu, s = this._s, water = this.water;
		for ( let i = 0; i < this.count; i ++ ) {
			const o = i * 4;
			water.surfaceAt( inp[ o ], inp[ o + 1 ], s );
			out[ o ] = s.height;
			out[ o + 1 ] = s.nx;
			out[ o + 2 ] = s.nz;
			out[ o + 3 ] = s.level - s.depth;
		}
		this.resultInputs.set( inp );
		this.cpuValid = true;
		this.version ++;
		this.resultTime = G.time.value;
	}
	// WGSL camera water state, for any consumer that asks: ( height, nx, nz, floor ) at the camera
	cameraState() {
		const mk = ( e ) => {
			const o = new String( e ); // eslint-disable-line no-new-wrappers
			o.module = null;
			return o;
		};
		const r = mk( 'vec4f( frame.cameraWaterHeight, 0.0, 0.0, -40.0 )' );
		r.x = mk( 'frame.cameraWaterHeight' );
		r.y = mk( '0.0' );
		r.z = mk( '0.0' );
		r.w = mk( '-40.0' );
		return r;
	}
}
