export type Point={x:number;y:number;z:number;visibility?:number};
export type FrameFeatures={timestamp:number;left_hand:Point[];right_hand:Point[];pose:Point[]};
export type ServerMessage={type:string;message?:string;label?:string;text?:string;confidence?:number;accepted?:boolean;stable?:boolean;model_loaded?:boolean;classes?:string[];confidence_threshold?:number;topk?:Array<{label:string;confidence:number}>};
