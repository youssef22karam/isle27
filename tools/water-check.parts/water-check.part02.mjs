	for ( const [ name, x, y, z ] of [ [ 'a storm from the beach', 0, 2.2, 352 ], [ 'a storm from the surf', 0, 3, 420 ] ] ) {
		device.pushErrorScope( 'validation' );
		let thrown = null, eye = null;
		try {
			GPU.beginFrame();
			G.time.value += 1 / 60;
			camera.position.set( x, y, z );
			camera.lookAt( 0, 0, 900 );
			camera.updateMatrixWorld();
			eye = water.update( 1 / 60, camera );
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
		check( ! thrown && ! scope && eye && Number.isFinite( eye.surface ), `frame: ${ name }${ thrown ? ' ' + thrown.message.slice( 0, 300 ) : scope ? ' ' + scope.message.slice( 0, 600 ) : ` (surface ${ eye.surface.toFixed( 2 ) } m, Hs ${ water.seaHs.toFixed( 1 ) } m, breakers ${ water.stats().breaker.toFixed( 1 ) } m)` }` );
	}
	// -------------------------------------------------------------------------------------------- pictures
	// Given an outDir: the surface as the processor's copy has it (proved equal to the shader's below), drawn over
	// a smooth made-up island with a scalloped shore — from above across a beach, and side-on through the surf.
	if ( outDir ) {
		const isle = {
			res: 64, size: 2048, texel: 32, origin: - 1024, offsetX: 256 * 157, offsetZ: - 256 * 273, fLevel: new Float32Array( 1 ), // (far from the world's origin)
			heightAt( x, z ) {
				const r = Math.hypot( x, z ), th = Math.atan2( z, x ), rs = 300 + 22 * Math.sin( th * 5 + 0.6 ) + 9 * Math.sin( th * 11 );
				const d = r - rs; // metres seaward of the shoreline
				return d < 0 ? Math.min( - d * 0.066, 14 ) : - Math.min( d * 0.045 + d * d * 0.00012, 46 );
			},
		};
		const keepData = water.data, keepField = water.shoreField;
		water.data = isle;
		water.setShoreField( Sea.prepareShoreField( computeShoreField( isle, { res: 512, swellDir: [ - 0.12, - 1 ] } ) ) );
		const o = {};
		const topView = ( name, st, h, t ) => {
			setSea( st, h );
			for ( let i = 0; i < t; i ++ ) water._advance( 0.5 );
			const Wp = 520, x0 = - 230, z0 = 255, span = 460, img = new Uint8Array( Wp * Wp * 3 ), L = [ 0.5, 0.62, 0.6 ];
			for ( let j = 0; j < Wp; j ++ ) for ( let i = 0; i < Wp; i ++ ) {
				const x = x0 + ( i + 0.5 ) / Wp * span, z = z0 + ( Wp - 1 - j + 0.5 ) / Wp * span, sf = water.surfaceAt( x, z, o ), q = ( j * Wp + i ) * 3;
				if ( sf.depth <= 0 ) { const g = 150 + Math.min( 60, - sf.depth * 22 ); img[ q ] = g + 40; img[ q + 1 ] = g + 22; img[ q + 2 ] = g - 30; continue; }
				const ny = Math.sqrt( Math.max( 1 - sf.nx * sf.nx - sf.nz * sf.nz, 0 ) ), lit = Math.max( 0, sf.nx * L[ 0 ] + ny * L[ 1 ] + sf.nz * L[ 2 ] );
				const shade = 0.25 + 1.25 * Math.pow( lit, 3 ), shallow = Math.exp( - sf.depth / 3 );
				img[ q ] = Math.min( 255, ( 12 + 120 * shallow ) * shade ); img[ q + 1 ] = Math.min( 255, ( 70 + 110 * shallow ) * shade ); img[ q + 2 ] = Math.min( 255, ( 120 + 60 * shallow ) * shade );
			}
			writeFileSync( join( outDir, name + '.png' ), png( img, Wp, Wp ) );
		};
		topView( 'waves-clear', 0, 1, 40 );
		topView( 'waves-storm', 1, 1, 40 );
		// side-on: 30 m of beach and 260 m of sea along +z at x = 20; 1 px = 0.3 m across, 0.05 m up (6x exaggerated)
		const section = ( name, st, h ) => {
			setSea( st, h );
			for ( let i = 0; i < 37; i ++ ) water._advance( 0.5 );
			const Ws = 960, Hs = 330, rows = 3, img = new Uint8Array( Ws * Hs * rows * 3 ), xs = 20, top = 6.5, zShore = ( () => { let z = 250; while ( isle.heightAt( xs, z ) > 0 ) z += 0.05; return z; } )();
			for ( let r = 0; r < rows; r ++ ) {
				for ( let i = 0; i < Ws; i ++ ) {
					const z = zShore - 30 + i * 0.3, sf = water.surfaceAt( xs, z, o ), bed = isle.heightAt( xs, z ), surf = sf.depth > 0 ? sf.height : - 1e9;
					for ( let j = 0; j < Hs; j ++ ) {
						const y = top - j * 0.05, q = ( ( r * Hs + j ) * Ws + i ) * 3;
						let c = [ 232, 240, 246 ];
						if ( y < bed ) c = [ 205, 180, 120 ]; else if ( y < surf ) c = [ 40, 120, 170 ];
						if ( Math.abs( y ) < 0.026 && y >= bed ) c = [ 150, 160, 170 ];
						if ( Math.abs( y - surf ) < 0.06 ) c = [ 10, 40, 80 ];
						img[ q ] = c[ 0 ]; img[ q + 1 ] = c[ 1 ]; img[ q + 2 ] = c[ 2 ];
					}
				}
				for ( let i = 0; i < 5; i ++ ) water._advance( 0.5 ); // 2.5 s between the rows
			}
			writeFileSync( join( outDir, name + '.png' ), png( img, Ws, Hs * rows ) );
		};
		section( 'surf-section-clear', 0, 1 );
		section( 'surf-section-storm', 1, 1 );
		console.log( 'pictures: waves-clear, waves-storm, surf-section-clear, surf-section-storm (.png) in ' + outDir );
		water.data = keepData;
		water.setShoreField( keepField );
	}
	// -------------------------------------------------------------------------------------------- 5. the shader itself
	// Dawn's null backend does not run shaders. wgsl_reflect's interpreter does (npm i --no-save wgsl_reflect):
	// the wave module's own WGSL, fed the very uniform block the page uploads, is executed here on the processor
	// and held against the processor's copy, against finite differences, and against itself over time.
	let WR = null;
	try { WR = await import( pathToFileURL( join( root, 'node_modules/wgsl_reflect/wgsl_reflect.module.js' ) ).href ); } catch ( e ) { console.log( 'skip the shader on the processor (npm i --no-save wgsl_reflect)' ); }
	if ( WR && ! process.env.WATER_CHECK_QUICK ) {
		const { WAVES_WGSL } = await import( src( 'water/WaveWGSL.js' ) );
		const NOUT = 24;
		const code = `
${ water.params.wgsl }
@group(0) @binding(0) var<uniform> water: ${ water.params.structName };
struct FrameU { seaLevel: f32, time: f32 }
@group(0) @binding(1) var<uniform> frame: FrameU;
@group(0) @binding(2) var<storage, read> shoreTex: array<vec4f>;
@group(0) @binding(3) var<storage, read> heightTex: array<f32>;
@group(0) @binding(4) var<storage, read> qIn: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> qOut: array<f32>;
const PI: f32 = 3.14159265;
fn sat( x: f32 ) -> f32 { return clamp( x, 0.0, 1.0 ); }
fn perlin2( p: vec2f ) -> f32 { return sin( p.x * 1.3 + 0.4 ) * cos( p.y * 1.7 + 1.1 ) * 0.6; }
fn shoreTexel( i: vec2i ) -> vec4f { return shoreTex[ u32( i.y ) * ${ field.res }u + u32( i.x ) ]; }
fn terrainShoreSample( xz: vec2f ) -> vec4f {
	let f = ( xz - vec2f( ${ origin }.0 ) ) / ${ size }.0 * ${ field.res }.0 - 0.5;
	let fc = clamp( f, vec2f( 0.0 ), vec2f( ${ field.res }.0 - 1.001 ) );
	let ii = vec2i( floor( fc ) );
	let t = fract( fc );
	return mix( mix( shoreTexel( ii ), shoreTexel( ii + vec2i( 1, 0 ) ), t.x ), mix( shoreTexel( ii + vec2i( 0, 1 ) ), shoreTexel( ii + vec2i( 1, 1 ) ), t.x ), t.y );
}
fn terrainHeightAt( xz: vec2f ) -> f32 {
	let i = clamp( vec2i( floor( ( xz - vec2f( ${ origin }.0 ) ) / ${ texel }.0 ) ), vec2i( 0 ), vec2i( ${ res - 1 } ) );
	return heightTex[ u32( i.y ) * ${ res }u + u32( i.x ) ];
}
${ WAVES_WGSL }
@compute @workgroup_size(1) fn waves( @builtin(global_invocation_id) id: vec3u ) {
	let q = qIn[ id.x ];
	let o = id.x * ${ NOUT }u;
	let d = seaDisplace( q.xy, q.z, 0.01 );
	let s = seaSurface( q.xy, q.z, 0.001 );
	let w = shoreWave( q.xy, q.z, true );
	qOut[ o ] = d.x; qOut[ o + 1u ] = d.y; qOut[ o + 2u ] = d.z;
	qOut[ o + 3u ] = s.slope.x; qOut[ o + 4u ] = s.slope.y; qOut[ o + 5u ] = s.jac; qOut[ o + 6u ] = s.height; qOut[ o + 7u ] = s.lost;
	qOut[ o + 8u ] = w.x; qOut[ o + 9u ] = w.y; qOut[ o + 10u ] = w.env; qOut[ o + 11u ] = w.slope; qOut[ o + 12u ] = w.foam; qOut[ o + 13u ] = w.trail;
	qOut[ o + 14u ] = w.dir.x; qOut[ o + 15u ] = w.dir.y; qOut[ o + 16u ] = w.face; qOut[ o + 17u ] = w.u; qOut[ o + 18u ] = w.lam;
	qOut[ o + 19u ] = seaTroughFloor( d.y + w.y, q.z );
}
@compute @workgroup_size(1) fn swash( @builtin(global_invocation_id) id: vec3u ) {
	let q = qIn[ id.x ];
	let o = id.x * ${ NOUT }u;
	let r = shoreSwashAt( q.xy, q.w );
	qOut[ o ] = r.thick; qOut[ o + 1u ] = r.front; qOut[ o + 2u ] = r.tau; qOut[ o + 3u ] = r.foam; qOut[ o + 4u ] = r.wet; qOut[ o + 5u ] = r.gloss; qOut[ o + 6u ] = r.mark;
}
`;
		const exec = new WR.WgslExec( new WR.WgslParser().parse( code ) );
		const frameU = new Float32Array( [ 0, 12.5, 0, 0 ] );
		const heightsF = Float32Array.from( heights );
		const run = ( kernel, pts ) => {
			water._advance( 0 );
			water.params._pack();
			const qIn = Float32Array.from( pts.flat() ), qOut = new Float32Array( pts.length * NOUT );
			exec.dispatchWorkgroups( kernel, [ pts.length, 1, 1 ], { 0: { 0: new Float32Array( water.params.data.slice( 0 ) ), 1: frameU, 2: field.data, 3: heightsF, 4: qIn, 5: qOut } } );
			return ( i, k ) => qOut[ i * NOUT + k ];
		};
		const ss = Sea.sstep, cl = Sea.clamp, wrapO = ( v ) => v - 32768 * Math.round( v / 32768 );
		// the processor's forward copies of the two displacements (WaterSheets solves them backward)
		const seaFwd = ( x, z, depth ) => {
			const Wv = water.wave; let sumA = 0, dx = 0, dy = 0, dz = 0;
			for ( let i = 0; i < Sea.SEA_N; i ++ ) {
				const att = ss( 0, Sea.SEA_WAVES[ i ].shoalDepth, depth ), th = Wv.kx[ i ] * x + Wv.kz[ i ] * z + Wv.ph[ i ], sn = Math.sin( th ) * Wv.ck[ i ] * att;
				dx -= Wv.kx[ i ] * sn; dz -= Wv.kz[ i ] * sn; dy += Wv.a[ i ] * Math.cos( th ) * att; sumA += Wv.a[ i ] * att;
			}
			const lim = Math.min( 1, Sea.SEA_TROUGH_SHARE * Math.max( depth, 0 ) / ( sumA + 1e-3 ) );
			return [ dx * lim, dy * lim, dz * lim ];
		};
		const shoreFwd = ( x, z, depth ) => {
			const sh = Sea.sampleShoreField( field, x, z, {} );
			if ( depth >= 26 || depth <= - 0.25 || ! sh.valid || sh.exposure < 1e-4 ) return null;
			const env = ( 1 - ss( 13, 26, depth ) ) * ss( - 0.25, 0.05, depth ) * cl( sh.exposure * 1.4, 0, 1 );
			if ( env <= 0 ) return null;
			const dx = sh.dx / sh.exposure, dz = sh.dz / sh.exposure, P = water._shoreP, SH = water.shoreState;
			const along = ( x + wrapO( data.offsetX ) ) * - Math.sin( water.swellAngle ) + ( z + wrapO( data.offsetZ ) ) * Math.cos( water.swellAngle );
			const lam = Math.sqrt( cl( depth, 0.3, 25 ) * 9.81 ) * P, sPh = water._phi - sh.T / P + Sea.shoreWobble( along ), m = Math.floor( sPh + 0.5 ), u = sPh - m;
			const S = { amplitude: water.surfAmp, variation: SH.variation.value, gamma: SH.gamma.value, breakSpan: SH.breakSpan.value };
			const A0 = Sea.shoreWaveAmp( m, along, S ), An = Sea.shoreWaveAmp( m + Math.sign( u ), along, S ), A = A0 + ( An - A0 ) * ss( 0.32, 0.5, Math.abs( u ) ) * 0.5;
			const dc = - data.heightAt( x + dx * u * lam, z + dz * u * lam ), dB = dc + ( depth - dc ) * ss( 0.3, 0.5, Math.abs( u ) );
			const pr = Sea.shoreProfile( u, lam, Sea.shoreBreak( A, dB, S, {} ), SH.curl.value, {} );
			return { x: pr.x * env, y: pr.y * env, u, env };
		};
		setSea( 0.6, 1.2 );
		for ( let t = 0; t < 40; t ++ ) water._advance( 0.37 );
		// (a) the trains and the shore wave: the shader against the processor, over the sea round the island
		const pts = [];
		for ( let i = 0; i < 160; i ++ ) { const a = i * 2.399, r = 361.5 + ( i * 37.7 ) % 560, x = Math.cos( a ) * r, z = Math.sin( a ) * r; pts.push( [ x, z, - data.heightAt( x, z ) + ( i % 7 === 0 ? 200 : 0 ), 0 ] ); }
		let g = run( 'waves', pts ), eSea = 0, eShore = 0, nShore = 0, bad = 0, eFloor = 0;
		pts.forEach( ( q, i ) => {
			const d = seaFwd( q[ 0 ], q[ 1 ], q[ 2 ] );
			eSea = Math.max( eSea, Math.abs( d[ 0 ] - g( i, 0 ) ), Math.abs( d[ 1 ] - g( i, 1 ) ), Math.abs( d[ 2 ] - g( i, 2 ) ) );
			for ( let k = 0; k < 20; k ++ ) if ( ! Number.isFinite( g( i, k ) ) ) bad ++;
			const w = shoreFwd( q[ 0 ], q[ 1 ], q[ 2 ] );
			if ( w ) {
				nShore ++;
				// (a 32-bit clock against a 64-bit one: skip the instants a parcel sits on a phase seam)
				if ( Math.abs( Math.abs( w.u ) - 0.5 ) > 0.01 && Math.abs( w.u + 0.09 ) > 0.004 ) eShore = Math.max( eShore, Math.abs( w.x - g( i, 8 ) ), Math.abs( w.y - g( i, 9 ) ) );
			}
			if ( q[ 2 ] > 1.6 ) eFloor = Math.max( eFloor, - g( i, 19 ) / q[ 2 ] );
		} );
		check( bad === 0 && eSea < 2e-3 && nShore > 40 && eShore < 0.03 && eFloor <= 0.8001, `shader = processor: the trains to ${ ( eSea * 1000 ).toFixed( 2 ) } mm, the shore wave to ${ ( eShore * 1000 ).toFixed( 1 ) } mm at ${ nShore } places; deepest trough takes ${ ( eFloor * 100 ).toFixed( 0 ) } % of the depth` );
		// (b) the normals: the shader's analytic slopes against finite differences of its own displaced surface
		const e = 0.05, base = [], nPts = 60;
		for ( let i = 0; i < nPts; i ++ ) { const x = 2000 + i * 61.3, z = - 900 + i * 17.9; base.push( [ x, z, 300, 0 ], [ x + e, z, 300, 0 ], [ x, z + e, 300, 0 ] ); }
		g = run( 'waves', base );
		let eN = 0, sN = 0, jMin = 1e9, jMax = - 1e9;
		for ( let i = 0; i < nPts; i ++ ) {
			const P = ( k ) => [ base[ i * 3 + k ][ 0 ] + g( i * 3 + k, 0 ), g( i * 3 + k, 1 ), base[ i * 3 + k ][ 1 ] + g( i * 3 + k, 2 ) ];
			const p0 = P( 0 ), px = P( 1 ), pz = P( 2 ), tx = px.map( ( v, k ) => v - p0[ k ] ), tz = pz.map( ( v, k ) => v - p0[ k ] );
			const n = [ tz[ 1 ] * tx[ 2 ] - tz[ 2 ] * tx[ 1 ], tz[ 2 ] * tx[ 0 ] - tz[ 0 ] * tx[ 2 ], tz[ 0 ] * tx[ 1 ] - tz[ 1 ] * tx[ 0 ] ];
			const fx = - n[ 0 ] / n[ 1 ], fz = - n[ 2 ] / n[ 1 ];
			eN = Math.max( eN, Math.abs( fx - g( i * 3, 3 ) ), Math.abs( fz - g( i * 3, 4 ) ) );
			sN = Math.max( sN, Math.hypot( fx, fz ) );
			jMin = Math.min( jMin, g( i * 3, 5 ) ); jMax = Math.max( jMax, g( i * 3, 5 ) );
		}
		check( eN < 0.02 && sN > 0.05, `the trains' analytic normal is the displaced surface's own: slopes up to ${ sN.toFixed( 2 ) } agree to ${ eN.toFixed( 4 ) }; Jacobian ${ jMin.toFixed( 2 ) } .. ${ jMax.toFixed( 2 ) }` );
		// (c) the shore wave's slope has the sign of the surface it draws (uphill toward the crest)
		const line = [];
		for ( let k = 0; k < 420; k ++ ) { const z = 362 + k * 0.2; line.push( [ 3, z, ( z - 360 ) * 0.05, 0 ] ); }
		g = run( 'waves', line );
		let agree = 0, steep = 0, foamMax = 0, trailMax = 0, yTop = - 1e9, yBot = 1e9;
		for ( let k = 1; k < line.length - 1; k ++ ) {
			// the next parcel SHOREWARD is the one before (dir points at the beach: -z here)
			const run1 = ( line[ k - 1 ][ 1 ] - line[ k ][ 1 ] ) * g( k, 15 ) + ( g( k - 1, 8 ) - g( k, 8 ) ), rise = g( k - 1, 9 ) - g( k, 9 );
			if ( Math.abs( rise ) > 0.004 && run1 > 0.02 && g( k, 10 ) > 0.5 && Math.abs( g( k, 11 ) ) > 0.03 ) { steep ++; if ( Math.sign( rise / run1 ) === Math.sign( g( k, 11 ) ) ) agree ++; }
			foamMax = Math.max( foamMax, g( k, 12 ) ); trailMax = Math.max( trailMax, g( k, 13 ) ); yTop = Math.max( yTop, g( k, 9 ) ); yBot = Math.min( yBot, g( k, 9 ) );
		}
		check( steep > 20 && agree / steep > 0.93 && trailMax > 0.1, `the shore wave across the surf zone: crest +${ yTop.toFixed( 2 ) } m, trough ${ yBot.toFixed( 2 ) } m, slope sign right at ${ agree } of ${ steep } places, whitewater ${ foamMax.toFixed( 2 ) }, lace ${ trailMax.toFixed( 2 ) }` );
		// (d) the swash and the trail on the beach, over three waves: nothing appears or vanishes in one step
		setSea( 0, 1 );
		const beach = [];
		for ( let k = 0; k < 14; k ++ ) { const y = - 0.3 + k * 0.14; beach.push( [ 3, 360 - y / 0.05, 0, y ] ); }
		let prev = null, jump = [ 0, 0, 0, 0 ], dry = 0, fade = 0, ghost = 0, edge = 0, top = - 1, wetTop = - 1, markMax = 0, foamTop = 0, badS = 0, minLow = 1e9, cov = 0, steps = 0;
		for ( let t = 0; t < 290; t ++ ) {
			water._advance( 0.1 );
			const gs = run( 'swash', beach ), cur = beach.map( ( q, i ) => [ gs( i, 0 ), gs( i, 4 ), gs( i, 6 ), gs( i, 3 ), gs( i, 1 ) ] );
			cur.forEach( ( v, i ) => {
				if ( ! v.every( Number.isFinite ) || v[ 0 ] < 0 || v[ 1 ] < 0 || v[ 1 ] > 1.0001 ) badS ++;
				if ( v[ 0 ] > 0.002 ) { top = Math.max( top, beach[ i ][ 3 ] ); cov ++; }
				if ( v[ 1 ] > 0.3 ) wetTop = Math.max( wetTop, beach[ i ][ 3 ] );
				markMax = Math.max( markMax, v[ 2 ] ); foamTop = Math.max( foamTop, v[ 3 ] );
				if ( beach[ i ][ 3 ] < - 0.08 ) minLow = Math.min( minLow, v[ 0 ] );
				if ( prev ) {
					const q = prev[ i ];
					for ( let k = 0; k < 4; k ++ ) jump[ k ] = Math.max( jump[ k ], Math.abs( v[ k ] - q[ k ] ) );
					dry = Math.max( dry, q[ 1 ] - v[ 1 ] ); // wet sand going dry at once
					fade = Math.max( fade, q[ 2 ] - v[ 2 ] ); // stranded foam vanishing at once
					if ( v[ 4 ] <= 0 && q[ 4 ] <= 0 ) ghost = Math.max( ghost, v[ 1 ] - q[ 1 ], v[ 2 ] - q[ 2 ] ); // wet or foam where the sheet has not just been
					if ( q[ 4 ] > 0 && v[ 4 ] <= 0 ) edge = Math.max( edge, Math.abs( v[ 2 ] - q[ 2 ] ) ); // stranded foam as the draining sheet's edge passes (an uprush hides what it runs over)
				}
			} );
			prev = cur; steps ++;
		}
		check( badS === 0 && top > 0.04 && wetTop >= top && minLow > 0.025 && jump[ 0 ] < 0.06 && dry < 0.08 && ghost < 0.05 && edge < 0.2 && cov < steps * beach.length * 0.8,
			`the swash over ${ ( steps * 0.1 / water._shoreP ).toFixed( 1 ) } waves: runs ${ top.toFixed( 2 ) } m up the sand, leaves it wet to ${ wetTop.toFixed( 2 ) } m, foam at its edge ${ foamTop.toFixed( 2 ) }, stranded ${ markMax.toFixed( 2 ) }; never thinner than ${ ( minLow * 100 ).toFixed( 1 ) } cm below the still water line. In 0.1 s: the film changes ${ ( jump[ 0 ] * 100 ).toFixed( 1 ) } cm at most, wet sand dries ${ dry.toFixed( 3 ) }, stranded foam changes ${ edge.toFixed( 3 ) } as the draining sheet's edge passes, nothing appears where the sheet has not been (${ ghost.toFixed( 3 ) })` );
	}
} catch ( e ) { failed ++; console.error( 'FAIL frames: ' + ( e.stack || e.message ).split( '\n' ).slice( 0, 5 ).join( ' | ' ) ); }
console.log( failed ? `\n${ failed } FAILED` : '\nall water checks passed' );
process.exit( failed ? 1 : 0 );
